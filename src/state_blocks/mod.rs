use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use serde::de::{self, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::adapters::{
    extract_tool_result_ids_any, extract_tool_use_ids_any, is_tool_result_message_any,
    is_tool_use_message_any,
};
use crate::telemetry::current_utc_rfc3339;

/// Maximum allowed length (in characters) for a normalized state key.
pub const MAX_STATE_KEY_LEN: usize = 256;

/// Maximum byte length stored for a `LiveStateEntry::content` snapshot.
pub const MAX_LIVE_STATE_CONTENT_BYTES: usize = 4_096;

/// Maximum byte length stored for a `SupersededRecord::summary`.
pub const MAX_SUPERSEDED_SUMMARY_BYTES: usize = 200;

/// Origin of a resolved state key on a message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StateKeySource {
    ExplicitMetadata,
    ExplicitMarker,
    AutoWidget { protocol: String },
}

/// Resolved state key and the mechanism that produced it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateKeyMatch {
    pub key: String,
    pub source: StateKeySource,
}

/// Record describing an earlier message superseded by a newer revision with the same `state_key`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupersededRecord {
    pub original_index: usize,
    pub state_key: String,
    pub superseded_by_index: usize,
    pub role: String,
    pub summary: String,
}

/// Latest persisted snapshot for a unique `state_key`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveStateEntry {
    pub state_key: String,
    pub source: StateKeySource,
    pub role: String,
    pub content: String,
    pub updated_at: String,
}

/// Output produced by `supersede_keyed_state_blocks`.
#[derive(Debug, Clone, PartialEq)]
pub struct SupersedeOutput {
    pub messages: Vec<Value>,
    pub original_indices: Vec<usize>,
    pub superseded: Vec<SupersededRecord>,
    pub latest_indices: BTreeSet<usize>,
    pub live_entries: Vec<LiveStateEntry>,
}

/// Normalizes a candidate state key: trims whitespace, rejects empty strings, rejects control
/// characters, and rejects keys exceeding `MAX_STATE_KEY_LEN` characters.
pub fn normalize_state_key(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().take(MAX_STATE_KEY_LEN + 1).count() > MAX_STATE_KEY_LEN {
        return None;
    }
    if trimmed.chars().any(char::is_control) {
        return None;
    }
    Some(trimmed.to_owned())
}

/// Extracts a hybrid state key from a message using explicit metadata, explicit text markers,
/// or automatic structured UI/widget envelope detection.
pub fn extract_state_key(msg: &Value) -> Option<StateKeyMatch> {
    // 1. Explicit metadata keys (highest precedence): top-level `state_key` or `metadata.state_key`.
    if let Some(key) = extract_explicit_metadata_key(msg) {
        return Some(StateKeyMatch {
            key,
            source: StateKeySource::ExplicitMetadata,
        });
    }

    // 2. Explicit text markers in message text/content blocks.
    let text_segments = collect_text_segments(msg);
    for seg in &text_segments {
        if let Some(key) = extract_explicit_marker_key(seg) {
            return Some(StateKeyMatch {
                key,
                source: StateKeySource::ExplicitMarker,
            });
        }
    }

    // 3. Automatic keying for structured UI / widget envelopes in JSON fields or fenced blocks.
    if let Some(m) = extract_auto_widget_from_value(msg) {
        return Some(m);
    }
    for seg in &text_segments {
        if let Some(m) = extract_auto_widget_from_text(seg) {
            return Some(m);
        }
    }

    None
}

/// Supersedes earlier occurrences of duplicate `state_key` messages while preserving:
/// - every index in `protected_indices`, and
/// - any earlier message required to keep `tool_use` / `tool_result` pairing valid.
pub fn supersede_keyed_state_blocks(
    messages: &[Value],
    protected_indices: &BTreeSet<usize>,
) -> SupersedeOutput {
    let n = messages.len();
    if n == 0 {
        return SupersedeOutput {
            messages: Vec::new(),
            original_indices: Vec::new(),
            superseded: Vec::new(),
            latest_indices: BTreeSet::new(),
            live_entries: Vec::new(),
        };
    }

    let matches: Vec<Option<StateKeyMatch>> = messages.iter().map(extract_state_key).collect();

    // Map each state_key to all original indices where it appears.
    let mut occurrences: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, m) in matches.iter().enumerate() {
        if let Some(matched) = m {
            occurrences
                .entry(matched.key.clone())
                .or_default()
                .push(idx);
        }
    }

    let mut latest_by_key: BTreeMap<String, usize> = BTreeMap::new();
    let mut drop_candidates: HashMap<usize, (String, usize)> = HashMap::new();
    for (key, idxs) in &occurrences {
        if let Some(&last_idx) = idxs.last() {
            latest_by_key.insert(key.clone(), last_idx);
            if idxs.len() > 1 {
                for &earlier_idx in &idxs[..idxs.len() - 1] {
                    if !protected_indices.contains(&earlier_idx) {
                        drop_candidates.insert(earlier_idx, (key.clone(), last_idx));
                    }
                }
            }
        }
    }

    // Initially keep every index that is not a drop candidate.
    let mut keep: Vec<bool> = (0..n).map(|i| !drop_candidates.contains_key(&i)).collect();

    // Safety invariant: never break tool_use / tool_result pairing across surviving messages.
    preserve_tool_pairing(messages, &mut keep);

    let mut out_messages = Vec::with_capacity(n);
    let mut original_indices = Vec::with_capacity(n);
    let mut orig_to_new: HashMap<usize, usize> = HashMap::with_capacity(n);
    let mut superseded = Vec::new();

    for (orig_idx, msg) in messages.iter().enumerate() {
        if keep[orig_idx] {
            let new_idx = out_messages.len();
            orig_to_new.insert(orig_idx, new_idx);
            original_indices.push(orig_idx);
            out_messages.push(msg.clone());
        } else if let Some((state_key, superseded_by_index)) = drop_candidates.get(&orig_idx) {
            superseded.push(SupersededRecord {
                original_index: orig_idx,
                state_key: state_key.clone(),
                superseded_by_index: *superseded_by_index,
                role: message_role(msg),
                summary: summarize_message(msg, MAX_SUPERSEDED_SUMMARY_BYTES),
            });
        }
    }

    let mut latest_indices = BTreeSet::new();
    let mut live_entries = Vec::with_capacity(latest_by_key.len());
    let now = current_utc_rfc3339();

    for (key, orig_idx) in latest_by_key {
        if let Some(&new_idx) = orig_to_new.get(&orig_idx) {
            latest_indices.insert(new_idx);
        }
        if let Some(matched) = &matches[orig_idx] {
            let msg = &messages[orig_idx];
            live_entries.push(LiveStateEntry {
                state_key: key,
                source: matched.source.clone(),
                role: message_role(msg),
                content: extract_live_content(msg, MAX_LIVE_STATE_CONTENT_BYTES),
                updated_at: now.clone(),
            });
        }
    }

    SupersedeOutput {
        messages: out_messages,
        original_indices,
        superseded,
        latest_indices,
        live_entries,
    }
}

/// Extracts the latest `LiveStateEntry` snapshot for every distinct `state_key` present in
/// `messages` without cloning the message list.
///
/// Produces the same `live_entries` ordering and content as
/// `supersede_keyed_state_blocks(messages, &BTreeSet::new()).live_entries`.
pub fn extract_live_state_entries(messages: &[Value]) -> Vec<LiveStateEntry> {
    let mut latest_by_key: BTreeMap<String, (usize, StateKeySource)> = BTreeMap::new();
    for (idx, msg) in messages.iter().enumerate() {
        if let Some(matched) = extract_state_key(msg) {
            latest_by_key.insert(matched.key, (idx, matched.source));
        }
    }
    if latest_by_key.is_empty() {
        return Vec::new();
    }

    let now = current_utc_rfc3339();
    latest_by_key
        .into_iter()
        .map(|(state_key, (orig_idx, source))| {
            let msg = &messages[orig_idx];
            LiveStateEntry {
                state_key,
                source,
                role: message_role(msg),
                content: extract_live_content(msg, MAX_LIVE_STATE_CONTENT_BYTES),
                updated_at: now.clone(),
            }
        })
        .collect()
}

fn preserve_tool_pairing(messages: &[Value], keep: &mut [bool]) {
    let mut use_indices_by_id: HashMap<String, Vec<usize>> = HashMap::new();
    let mut result_indices_by_id: HashMap<String, Vec<usize>> = HashMap::new();

    for (idx, msg) in messages.iter().enumerate() {
        let use_ids = extract_tool_use_ids_any(msg);
        let result_ids = extract_tool_result_ids_any(msg);
        // Gemini `functionCall` / `functionResponse` parts may omit an explicit `id`.
        // Conservatively retain ID-less tool messages so superseding never orphans a counterpart.
        if (is_tool_use_message_any(msg) && use_ids.is_empty())
            || (is_tool_result_message_any(msg) && result_ids.is_empty())
        {
            keep[idx] = true;
        }
        for id in use_ids {
            use_indices_by_id.entry(id).or_default().push(idx);
        }
        for id in result_ids {
            result_indices_by_id.entry(id).or_default().push(idx);
        }
    }

    // Iterate to a fixed point in case keeping a paired message introduces another tool ID.
    let mut changed = true;
    while changed {
        changed = false;
        let mut needed_ids: HashSet<String> = HashSet::new();
        for (idx, msg) in messages.iter().enumerate() {
            if !keep[idx] {
                continue;
            }
            for id in extract_tool_use_ids_any(msg) {
                needed_ids.insert(id);
            }
            for id in extract_tool_result_ids_any(msg) {
                needed_ids.insert(id);
            }
        }
        for id in needed_ids {
            if let Some(idxs) = use_indices_by_id.get(&id) {
                for &i in idxs {
                    if !keep[i] {
                        keep[i] = true;
                        changed = true;
                    }
                }
            }
            if let Some(idxs) = result_indices_by_id.get(&id) {
                for &i in idxs {
                    if !keep[i] {
                        keep[i] = true;
                        changed = true;
                    }
                }
            }
        }
    }
}

fn extract_explicit_metadata_key(msg: &Value) -> Option<String> {
    let obj = msg.as_object()?;
    if let Some(k) = obj
        .get("state_key")
        .and_then(Value::as_str)
        .and_then(normalize_state_key)
    {
        return Some(k);
    }
    if let Some(k) = obj
        .get("metadata")
        .and_then(Value::as_object)
        .and_then(|m| m.get("state_key"))
        .and_then(Value::as_str)
        .and_then(normalize_state_key)
    {
        return Some(k);
    }
    if let Some(k) = obj
        .get("extra")
        .and_then(Value::as_object)
        .and_then(|e| {
            e.get("state_key").or_else(|| {
                e.get("metadata")
                    .and_then(Value::as_object)
                    .and_then(|m| m.get("state_key"))
            })
        })
        .and_then(Value::as_str)
        .and_then(normalize_state_key)
    {
        return Some(k);
    }
    // Check structured content blocks / parts for explicit `state_key` or `metadata.state_key`.
    for container_key in ["content", "parts"] {
        if let Some(blocks) = obj.get(container_key).and_then(Value::as_array) {
            for block in blocks {
                if let Some(b_obj) = block.as_object() {
                    if let Some(k) = b_obj
                        .get("state_key")
                        .and_then(Value::as_str)
                        .and_then(normalize_state_key)
                    {
                        return Some(k);
                    }
                    if let Some(k) = b_obj
                        .get("metadata")
                        .and_then(Value::as_object)
                        .and_then(|m| m.get("state_key"))
                        .and_then(Value::as_str)
                        .and_then(normalize_state_key)
                    {
                        return Some(k);
                    }
                }
            }
        }
    }
    None
}

fn extract_explicit_marker_key(text: &str) -> Option<String> {
    if let Some(k) = parse_state_block_tag_key(text) {
        return Some(k);
    }
    if let Some(k) = parse_html_comment_state_key(text) {
        return Some(k);
    }
    None
}

fn parse_state_block_tag_key(text: &str) -> Option<String> {
    let mut rest = text;
    while let Some(pos) = rest.find("<state_block") {
        let after = &rest[pos + "<state_block".len()..];
        let tag_end = after.find('>')?;
        let attrs = &after[..tag_end];
        if let Some(val) = parse_attr_value(attrs, "key")
            && let Some(norm) = normalize_state_key(&val)
        {
            return Some(norm);
        }
        rest = &after[tag_end + 1..];
    }
    None
}

fn parse_attr_value(attrs: &str, name: &str) -> Option<String> {
    let mut rest = attrs;
    while let Some(pos) = rest.find(name) {
        // Ensure attribute name starts on a word/whitespace boundary.
        let valid_start = pos == 0
            || rest[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace());
        let after_name = &rest[pos + name.len()..];
        if !valid_start {
            rest = after_name;
            continue;
        }
        let after_ws = after_name.trim_start();
        let Some(after_eq) = after_ws.strip_prefix('=') else {
            rest = after_name;
            continue;
        };
        let after_eq = after_eq.trim_start();
        let Some(quote) = after_eq.chars().next().filter(|&c| c == '"' || c == '\'') else {
            rest = after_eq;
            continue;
        };
        let content = &after_eq[quote.len_utf8()..];
        let end = content.find(quote)?;
        return Some(content[..end].to_owned());
    }
    None
}

fn parse_html_comment_state_key(text: &str) -> Option<String> {
    let mut rest = text;
    while let Some(start) = rest.find("<!--") {
        let after_start = &rest[start + 4..];
        let end = after_start.find("-->")?;
        let body = after_start[..end].trim();
        if let Some(raw_val) = body.strip_prefix("state_key:")
            && let Some(norm) = normalize_state_key(raw_val)
        {
            return Some(norm);
        }
        rest = &after_start[end + 3..];
    }
    None
}

fn extract_auto_widget_from_value(msg: &Value) -> Option<StateKeyMatch> {
    let obj = msg.as_object()?;
    // Check top-level message object itself.
    if let Some(m) = classify_widget_json(obj) {
        return Some(m);
    }
    // Check `extra` and structured `content`/`parts` blocks.
    if let Some(extra) = obj.get("extra").and_then(Value::as_object)
        && let Some(m) = classify_widget_json(extra)
    {
        return Some(m);
    }
    for container_key in ["content", "parts"] {
        if let Some(blocks) = obj.get(container_key).and_then(Value::as_array) {
            for block in blocks {
                if let Some(b_obj) = block.as_object()
                    && let Some(m) = classify_widget_json(b_obj)
                {
                    return Some(m);
                }
            }
        }
    }
    None
}

#[derive(Default)]
struct WidgetTopLevelMeta {
    // Priority order matching `classify_widget_json`: schema, protocol, type.
    protocol_slots: [Option<&'static str>; 3],
    // Priority order matching `extract_widget_id_or_kind`:
    // state_key, widget_id, surface_id, surfaceId, id, key, kind, title.
    id_slots: [Option<String>; 8],
}

impl WidgetTopLevelMeta {
    fn protocol(&self) -> Option<&'static str> {
        self.protocol_slots.into_iter().flatten().next()
    }

    fn id_or_kind(&self) -> Option<String> {
        self.id_slots.iter().flatten().next().cloned()
    }

    fn into_state_key_match(self) -> Option<StateKeyMatch> {
        let protocol = self.protocol()?;
        let id_or_kind = self.id_or_kind().unwrap_or_else(|| "default".to_owned());
        let key = normalize_state_key(&format!("widget:{protocol}:{id_or_kind}"))?;
        Some(StateKeyMatch {
            key,
            source: StateKeySource::AutoWidget {
                protocol: protocol.to_owned(),
            },
        })
    }
}

enum WidgetMetaKey {
    Protocol(usize),
    Id(usize),
    Other,
}

impl<'de> Deserialize<'de> for WidgetMetaKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        struct KeyVisitor;

        impl Visitor<'_> for KeyVisitor {
            type Value = WidgetMetaKey;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object key")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(match v {
                    "schema" => WidgetMetaKey::Protocol(0),
                    "protocol" => WidgetMetaKey::Protocol(1),
                    "type" => WidgetMetaKey::Protocol(2),
                    "state_key" => WidgetMetaKey::Id(0),
                    "widget_id" => WidgetMetaKey::Id(1),
                    "surface_id" => WidgetMetaKey::Id(2),
                    "surfaceId" => WidgetMetaKey::Id(3),
                    "id" => WidgetMetaKey::Id(4),
                    "key" => WidgetMetaKey::Id(5),
                    "kind" => WidgetMetaKey::Id(6),
                    "title" => WidgetMetaKey::Id(7),
                    _ => WidgetMetaKey::Other,
                })
            }
        }

        deserializer.deserialize_str(KeyVisitor)
    }
}

struct OptionalProtocolVal(Option<&'static str>);

impl<'de> Deserialize<'de> for OptionalProtocolVal {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        struct ValVisitor;

        impl<'de> Visitor<'de> for ValVisitor {
            type Value = OptionalProtocolVal;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any JSON value")
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(OptionalProtocolVal(None))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(OptionalProtocolVal(None))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(OptionalProtocolVal(None))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptionalProtocolVal(None))
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(OptionalProtocolVal(canonical_widget_protocol(v)))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(OptionalProtocolVal(None))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(OptionalProtocolVal(None))
            }
            fn visit_some<D2>(self, deserializer: D2) -> Result<Self::Value, D2::Error>
            where
                D2: de::Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(OptionalProtocolVal(None))
            }
            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(OptionalProtocolVal(None))
            }
        }

        deserializer.deserialize_any(ValVisitor)
    }
}

struct OptionalNormalizedKeyVal(Option<String>);

impl<'de> Deserialize<'de> for OptionalNormalizedKeyVal {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        struct ValVisitor;

        impl<'de> Visitor<'de> for ValVisitor {
            type Value = OptionalNormalizedKeyVal;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any JSON value")
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(OptionalNormalizedKeyVal(None))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(OptionalNormalizedKeyVal(None))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(OptionalNormalizedKeyVal(None))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptionalNormalizedKeyVal(None))
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(OptionalNormalizedKeyVal(normalize_state_key(v)))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(OptionalNormalizedKeyVal(None))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(OptionalNormalizedKeyVal(None))
            }
            fn visit_some<D2>(self, deserializer: D2) -> Result<Self::Value, D2::Error>
            where
                D2: de::Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(OptionalNormalizedKeyVal(None))
            }
            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(OptionalNormalizedKeyVal(None))
            }
        }

        deserializer.deserialize_any(ValVisitor)
    }
}

struct WidgetTopLevelMetaOption(Option<WidgetTopLevelMeta>);

impl<'de> Deserialize<'de> for WidgetTopLevelMetaOption {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        struct RootVisitor;

        impl<'de> Visitor<'de> for RootVisitor {
            type Value = WidgetTopLevelMetaOption;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(WidgetTopLevelMetaOption(None))
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(WidgetTopLevelMetaOption(None))
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(WidgetTopLevelMetaOption(None))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(WidgetTopLevelMetaOption(None))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(WidgetTopLevelMetaOption(None))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(WidgetTopLevelMetaOption(None))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(WidgetTopLevelMetaOption(None))
            }
            fn visit_some<D2>(self, deserializer: D2) -> Result<Self::Value, D2::Error>
            where
                D2: de::Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(WidgetTopLevelMetaOption(None))
            }
            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut meta = WidgetTopLevelMeta::default();
                while let Some(key) = map.next_key::<WidgetMetaKey>()? {
                    match key {
                        WidgetMetaKey::Protocol(slot) => {
                            meta.protocol_slots[slot] = map.next_value::<OptionalProtocolVal>()?.0;
                        }
                        WidgetMetaKey::Id(slot) => {
                            meta.id_slots[slot] = map.next_value::<OptionalNormalizedKeyVal>()?.0;
                        }
                        WidgetMetaKey::Other => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(WidgetTopLevelMetaOption(Some(meta)))
            }
        }

        deserializer.deserialize_any(RootVisitor)
    }
}

/// Streams a JSON object from `input` in `O(1)` memory, extracting only the top-level widget
/// protocol and identifier metadata fields while skipping all sibling fields and nested payloads
/// via `IgnoredAny` (never constructing a `serde_json::Value` tree).
fn parse_widget_meta_streaming(input: &str) -> Option<WidgetTopLevelMeta> {
    let mut de = serde_json::Deserializer::from_str(input);
    let parsed = WidgetTopLevelMetaOption::deserialize(&mut de).ok()?;
    de.end().ok()?;
    parsed.0
}

fn extract_auto_widget_from_text(text: &str) -> Option<StateKeyMatch> {
    // 1. Check fenced code blocks (```openui, ```ag-ui, ```a2ui, ```choice-ui, ```t3.widget.v1, ```json).
    let mut rest = text;
    while let Some(fence_start) = rest.find("```") {
        let after_fence = &rest[fence_start + 3..];
        let line_end = after_fence.find('\n')?;
        let lang = after_fence[..line_end].trim();
        let body_start = &after_fence[line_end + 1..];
        let body_end = body_start.find("```")?;
        let body = body_start[..body_end].trim();

        if let Some(protocol) = canonical_widget_protocol(lang) {
            let id_or_kind = parse_widget_meta_streaming(body)
                .and_then(|meta| meta.id_or_kind())
                .unwrap_or_else(|| "default".to_owned());
            if let Some(key) = normalize_state_key(&format!("widget:{protocol}:{id_or_kind}")) {
                return Some(StateKeyMatch {
                    key,
                    source: StateKeySource::AutoWidget {
                        protocol: protocol.to_owned(),
                    },
                });
            }
        } else if (lang.is_empty() || lang.eq_ignore_ascii_case("json"))
            && let Some(meta) = parse_widget_meta_streaming(body)
            && let Some(m) = meta.into_state_key_match()
        {
            return Some(m);
        }

        rest = &body_start[body_end + 3..];
    }

    // 2. Check whether the entire trimmed text is a standalone widget JSON object.
    let trimmed = text.trim();
    if trimmed.starts_with('{')
        && trimmed.ends_with('}')
        && let Some(meta) = parse_widget_meta_streaming(trimmed)
        && let Some(m) = meta.into_state_key_match()
    {
        return Some(m);
    }

    None
}

fn classify_widget_json(obj: &serde_json::Map<String, Value>) -> Option<StateKeyMatch> {
    let mut protocol: Option<&'static str> = None;

    for field in ["schema", "protocol", "type"] {
        if let Some(raw) = obj.get(field).and_then(Value::as_str)
            && let Some(p) = canonical_widget_protocol(raw)
        {
            protocol = Some(p);
            break;
        }
    }

    let protocol = protocol?;
    let id_or_kind = extract_widget_id_or_kind(obj).unwrap_or_else(|| "default".to_owned());
    let key = normalize_state_key(&format!("widget:{protocol}:{id_or_kind}"))?;
    Some(StateKeyMatch {
        key,
        source: StateKeySource::AutoWidget {
            protocol: protocol.to_owned(),
        },
    })
}

fn canonical_widget_protocol(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("openui") {
        Some("openui")
    } else if trimmed.eq_ignore_ascii_case("ag-ui") || trimmed.eq_ignore_ascii_case("agui") {
        Some("ag-ui")
    } else if trimmed.eq_ignore_ascii_case("a2ui") {
        Some("a2ui")
    } else if trimmed.eq_ignore_ascii_case("choice-ui") || trimmed.eq_ignore_ascii_case("choice_ui")
    {
        Some("choice-ui")
    } else if trimmed.eq_ignore_ascii_case("t3.widget.v1") {
        Some("t3.widget.v1")
    } else {
        None
    }
}

fn extract_widget_id_or_kind(obj: &serde_json::Map<String, Value>) -> Option<String> {
    for field in [
        "state_key",
        "widget_id",
        "surface_id",
        "surfaceId",
        "id",
        "key",
        "kind",
        "title",
    ] {
        if let Some(raw) = obj.get(field).and_then(Value::as_str)
            && let Some(norm) = normalize_state_key(raw)
        {
            return Some(norm);
        }
    }
    None
}

fn collect_text_segments(msg: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    match msg.get("content") {
        Some(Value::String(s)) => out.push(s.as_str()),
        Some(Value::Array(blocks)) => {
            for block in blocks {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    out.push(t);
                }
            }
        }
        _ => {}
    }
    if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
        for part in parts {
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                out.push(t);
            }
        }
    }
    out
}

fn message_role(msg: &Value) -> String {
    msg.get("role")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned()
}

fn join_segments_bounded(texts: &[&str], sep: char, max_bytes: usize) -> String {
    // Capture up to `max_bytes + 4` bytes so `truncate_utf8_with_ellipsis` knows if truncation
    // happened without allocating a multi-megabyte joined copy of a large turn.
    let cap = max_bytes.saturating_add(4);
    let mut combined = String::with_capacity(cap.min(4096));
    for (i, seg) in texts.iter().enumerate() {
        if combined.len() >= cap {
            break;
        }
        if i > 0 {
            combined.push(sep);
        }
        let rem = cap.saturating_sub(combined.len());
        if seg.len() <= rem {
            combined.push_str(seg);
        } else {
            let mut end = rem;
            while end > 0 && !seg.is_char_boundary(end) {
                end -= 1;
            }
            combined.push_str(&seg[..end]);
            if combined.len() <= max_bytes
                && end < seg.len()
                && let Some(ch) = seg[end..].chars().next()
            {
                combined.push(ch);
            }
            break;
        }
    }
    combined
}

/// Serializes `value` into a `String` capped to at most `max_bytes + 4` UTF-8 bytes so a large
/// structured message without text blocks is never materialized as a multi-megabyte JSON string.
fn serialize_value_bounded(value: &Value, max_bytes: usize) -> String {
    struct BoundedWriter {
        buf: Vec<u8>,
        limit: usize,
    }

    impl std::io::Write for BoundedWriter {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            let rem = self.limit.saturating_sub(self.buf.len());
            if rem == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "bounded",
                ));
            }
            let take = rem.min(data.len());
            self.buf.extend_from_slice(&data[..take]);
            if take < data.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "bounded",
                ));
            }
            Ok(take)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let cap = max_bytes.saturating_add(4);
    let mut writer = BoundedWriter {
        buf: Vec::with_capacity(cap.min(4096)),
        limit: cap,
    };
    let _ = serde_json::to_writer(&mut writer, value);
    let valid_len = match std::str::from_utf8(&writer.buf) {
        Ok(_) => writer.buf.len(),
        Err(e) => e.valid_up_to(),
    };
    writer.buf.truncate(valid_len);
    String::from_utf8(writer.buf).unwrap_or_default()
}

fn extract_live_content(msg: &Value, max_bytes: usize) -> String {
    let texts = collect_text_segments(msg);
    let combined = if texts.is_empty() {
        serialize_value_bounded(msg, max_bytes)
    } else {
        join_segments_bounded(&texts, '\n', max_bytes)
    };
    truncate_utf8_with_ellipsis(&combined, max_bytes)
}

fn summarize_message(msg: &Value, max_bytes: usize) -> String {
    let texts = collect_text_segments(msg);
    let raw = if texts.is_empty() {
        serialize_value_bounded(msg, max_bytes.saturating_mul(4))
    } else {
        join_segments_bounded(&texts, ' ', max_bytes.saturating_mul(4))
    };
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_utf8_with_ellipsis(&collapsed, max_bytes)
}

fn truncate_utf8_with_ellipsis(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let ellipsis = "...";
    if max_bytes <= ellipsis.len() {
        let mut end = max_bytes;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        return text[..end].to_owned();
    }
    let budget = max_bytes - ellipsis.len();
    let mut end = budget;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{ellipsis}", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn explicit_metadata_key_takes_precedence_over_markers_and_widgets() {
        let msg = json!({
            "role": "assistant",
            "state_key": "explicit:top",
            "metadata": { "state_key": "explicit:meta" },
            "content": "<state_block key=\"marker:ignored\">hello</state_block>\n```openui\n{\"id\":\"w1\"}\n```"
        });
        let matched = extract_state_key(&msg).expect("should extract key");
        assert_eq!(matched.key, "explicit:top");
        assert_eq!(matched.source, StateKeySource::ExplicitMetadata);

        let meta_only = json!({
            "role": "assistant",
            "metadata": { "state_key": "explicit:meta" },
            "content": "<!-- state_key: marker:ignored -->"
        });
        let matched_meta = extract_state_key(&meta_only).expect("should extract metadata key");
        assert_eq!(matched_meta.key, "explicit:meta");
        assert_eq!(matched_meta.source, StateKeySource::ExplicitMetadata);

        let extra_meta = json!({
            "role": "assistant",
            "extra": { "state_key": "explicit:extra" },
            "content": "plain"
        });
        let matched_extra = extract_state_key(&extra_meta).expect("should extract extra key");
        assert_eq!(matched_extra.key, "explicit:extra");
        assert_eq!(matched_extra.source, StateKeySource::ExplicitMetadata);
    }

    #[test]
    fn explicit_text_markers_support_double_single_quotes_and_html_comments() {
        let dq = json!({
            "role": "assistant",
            "content": "Update <state_block key=\"proj:a:status\">80%</state_block>"
        });
        assert_eq!(
            extract_state_key(&dq),
            Some(StateKeyMatch {
                key: "proj:a:status".to_owned(),
                source: StateKeySource::ExplicitMarker,
            })
        );

        let sq = json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "<state_block key='proj:b:status'>done</state_block>"}]
        });
        assert_eq!(
            extract_state_key(&sq),
            Some(StateKeyMatch {
                key: "proj:b:status".to_owned(),
                source: StateKeySource::ExplicitMarker,
            })
        );

        let comment = json!({
            "role": "assistant",
            "content": "<!-- state_key: proj:c:status -->\nAll green."
        });
        assert_eq!(
            extract_state_key(&comment),
            Some(StateKeyMatch {
                key: "proj:c:status".to_owned(),
                source: StateKeySource::ExplicitMarker,
            })
        );
    }

    #[test]
    fn auto_widget_keying_detects_all_protocols_and_fences() {
        let cases = vec![
            (
                json!({
                    "role": "assistant",
                    "content": "```t3.widget.v1\n{\"widget_id\":\"board-1\",\"kind\":\"table\"}\n```"
                }),
                "widget:t3.widget.v1:board-1",
                "t3.widget.v1",
            ),
            (
                json!({
                    "role": "assistant",
                    "content": "```openui\n{\"surfaceId\":\"dash\"}\n```"
                }),
                "widget:openui:dash",
                "openui",
            ),
            (
                json!({
                    "role": "assistant",
                    "content": "```ag-ui\n{\"id\":\"metrics\"}\n```"
                }),
                "widget:ag-ui:metrics",
                "ag-ui",
            ),
            (
                json!({
                    "role": "assistant",
                    "content": "```a2ui\n{\"surface_id\":\"panel-2\"}\n```"
                }),
                "widget:a2ui:panel-2",
                "a2ui",
            ),
            (
                json!({
                    "role": "assistant",
                    "content": "```choice-ui\n{\"title\":\"Pick target\"}\n```"
                }),
                "widget:choice-ui:Pick target",
                "choice-ui",
            ),
            (
                json!({
                    "role": "assistant",
                    "content": "{\"schema\":\"t3.widget.v1\",\"kind\":\"status\"}"
                }),
                "widget:t3.widget.v1:status",
                "t3.widget.v1",
            ),
            (
                json!({
                    "role": "assistant",
                    "protocol": "agui",
                    "content": "raw"
                }),
                "widget:ag-ui:default",
                "ag-ui",
            ),
            (
                json!({
                    "role": "assistant",
                    "type": "choice_ui",
                    "key": "confirm",
                    "content": "raw"
                }),
                "widget:choice-ui:confirm",
                "choice-ui",
            ),
        ];

        for (msg, expected_key, expected_protocol) in cases {
            let matched = extract_state_key(&msg).expect("expected auto widget key");
            assert_eq!(matched.key, expected_key);
            assert_eq!(
                matched.source,
                StateKeySource::AutoWidget {
                    protocol: expected_protocol.to_owned()
                }
            );
        }
    }

    #[test]
    fn key_normalization_trims_and_rejects_invalid_keys() {
        assert_eq!(normalize_state_key("  proj:x  "), Some("proj:x".to_owned()));
        assert_eq!(normalize_state_key(""), None);
        assert_eq!(normalize_state_key("   \t "), None);
        assert_eq!(normalize_state_key("bad\nkey"), None);
        assert_eq!(normalize_state_key("bad\0key"), None);
        assert_eq!(
            normalize_state_key(&"k".repeat(MAX_STATE_KEY_LEN + 1)),
            None
        );
        assert_eq!(
            normalize_state_key(&"k".repeat(MAX_STATE_KEY_LEN)).map(|s| s.len()),
            Some(MAX_STATE_KEY_LEN)
        );
    }

    #[test]
    fn supersede_keeps_latest_protected_and_paired_tool_messages() {
        let messages = vec![
            json!({
                "role": "assistant",
                "state_key": "status",
                "content": [
                    {"type": "text", "text": "v1"},
                    {"type": "tool_use", "id": "toolu_keep", "name": "read", "input": {}}
                ]
            }),
            json!({
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_keep", "content": "ok"}
                ]
            }),
            json!({
                "role": "assistant",
                "state_key": "status",
                "content": "v2 (superseded)"
            }),
            json!({
                "role": "assistant",
                "state_key": "status",
                "content": "v3 (protected)"
            }),
            json!({
                "role": "assistant",
                "state_key": "status",
                "content": "v4 (latest)"
            }),
        ];

        let mut protected = BTreeSet::new();
        protected.insert(3);

        let out = supersede_keyed_state_blocks(&messages, &protected);

        // idx 0 kept because toolu_keep is referenced by surviving idx 1.
        // idx 2 dropped and recorded as superseded by idx 4.
        // idx 3 kept because protected.
        // idx 4 kept as latest.
        assert_eq!(out.original_indices, vec![0, 1, 3, 4]);
        assert_eq!(out.superseded.len(), 1);
        assert_eq!(out.superseded[0].original_index, 2);
        assert_eq!(out.superseded[0].superseded_by_index, 4);
        assert_eq!(out.superseded[0].state_key, "status");
        assert!(out.latest_indices.contains(&3));
        assert_eq!(out.live_entries.len(), 1);
        assert_eq!(out.live_entries[0].state_key, "status");
        assert_eq!(out.live_entries[0].content, "v4 (latest)");
    }

    #[test]
    fn supersede_preserves_idless_gemini_function_call_and_response() {
        let messages = vec![
            json!({
                "role": "model",
                "state_key": "status",
                "parts": [
                    {"functionCall": {"name": "check_status", "args": {"id": 1}}}
                ]
            }),
            json!({
                "role": "user",
                "state_key": "status",
                "parts": [
                    {"functionResponse": {"name": "check_status", "response": {"ok": true}}}
                ]
            }),
            json!({
                "role": "model",
                "state_key": "status",
                "parts": [{"text": "stale status"}]
            }),
            json!({
                "role": "model",
                "state_key": "status",
                "parts": [{"text": "latest status"}]
            }),
        ];

        let out = supersede_keyed_state_blocks(&messages, &BTreeSet::new());

        // idx 0 (ID-less functionCall) and idx 1 (ID-less functionResponse) must be retained
        // so neither half of the Gemini tool exchange is orphaned.
        // idx 2 is superseded by idx 3.
        assert_eq!(out.original_indices, vec![0, 1, 3]);
        assert_eq!(out.superseded.len(), 1);
        assert_eq!(out.superseded[0].original_index, 2);
        assert_eq!(out.superseded[0].superseded_by_index, 3);
        assert!(out.latest_indices.contains(&2));
    }

    #[test]
    fn streaming_widget_meta_handles_field_priority_non_strings_and_bounded_live_content() {
        // Priority order must match `classify_widget_json` / `extract_widget_id_or_kind`
        // regardless of key order, and non-string values on higher-priority keys must fall through.
        let msg = json!({
            "role": "assistant",
            "content": "```json\n{\"type\":\"ag-ui\",\"id\":42,\"title\":\"fallback-title\",\"payload\":[{\"\":0},{\"\":1}],\"schema\":\"openui\",\"widget_id\":\"primary-id\",\"state_key\":\"   \"}\n```"
        });
        let matched = extract_state_key(&msg).expect("should match streaming widget");
        assert_eq!(matched.key, "widget:openui:primary-id");
        assert_eq!(
            matched.source,
            StateKeySource::AutoWidget {
                protocol: "openui".to_owned(),
            }
        );

        // Non-object JSON inside an explicit openui fence falls back to "default".
        let arr_fence = json!({
            "role": "assistant",
            "content": "```openui\n[1, 2, 3]\n```"
        });
        let arr_matched = extract_state_key(&arr_fence).expect("should match openui fence");
        assert_eq!(arr_matched.key, "widget:openui:default");

        // Structured widget message without text segments must bound `live_entries[0].content`
        // without serializing the entire huge object.
        let big_structured = json!({
            "role": "assistant",
            "schema": "openui",
            "id": "structured-big",
            "payload": "P".repeat(256 * 1024),
        });
        let entries = extract_live_state_entries(&[big_structured]);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].state_key, "widget:openui:structured-big");
        assert!(entries[0].content.len() <= MAX_LIVE_STATE_CONTENT_BYTES);
        assert!(entries[0].content.ends_with("..."));
    }
}
