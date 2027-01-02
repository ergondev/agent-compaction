use std::collections::VecDeque;
use std::fmt;
use std::io::{self, BufRead, BufReader, Read};

use serde::de::{self, Deserialize, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

/// Inline size of a single `serde_json::Value` slot (32 bytes on 64-bit targets).
const VALUE_SLOT_BYTES: usize = std::mem::size_of::<Value>();

/// Fixed heap allocation overhead charged per non-empty `String` or `Vec` buffer (allocator chunk
/// metadata + alignment padding).
const HEAP_ALLOC_OVERHEAD_BYTES: usize = 32;

/// Conservative memory cost per `BTreeMap<String, Value>` leaf-node bucket (1..=5 entries).
///
/// `serde_json::Map` uses `std::collections::BTreeMap<String, Value>` (`B = 6`, `CAPACITY = 11`
/// slots of `(String, Value)` plus header -> ~632 bytes on 64-bit targets, plus allocator overhead
/// and amortized internal nodes on splits at minimum fill of 5 entries). Charging 768 bytes per
/// 5-entry bucket (minimum 768 bytes for any non-empty map) never under-counts either tiny 1-key
/// objects (`{"":0}`) or large maps.
const BTREE_NODE_BYTES: usize = 768;
const BTREE_MIN_FILL_ENTRIES: usize = 5;

/// Maximum JSON nesting depth accepted by the budgeted deserializer (matches `serde_json`'s
/// default recursion limit).
const MAX_JSON_DEPTH: usize = 128;

/// Maximum byte length accepted for hook stdin metadata string fields (`session_id`,
/// `transcript_path`, `cwd`).
const MAX_HOOK_METADATA_STRING_BYTES: usize = 64 * 1024;

/// Minimum length (bytes) before a non-text base64/data-URI media payload is replaced with a short
/// placeholder during budgeted deserialization so embedded screenshots/attachments never blow the
/// per-element or ring AST budget.
const MIN_INLINE_MEDIA_BLOB_BYTES: usize = 16 * 1024;

/// Error marker used inside `serde::de::Error::custom` when a memory budget is exceeded.
const BUDGET_EXCEEDED_ERR: &str = "json ast memory budget exceeded";

/// Mutable AST memory budget tracker charged *during* `serde::Deserializer` traversal so
/// adversarial JSON aborts mid-parse the instant the budget is exceeded.
#[derive(Debug)]
pub(super) struct AstBudget {
    used: usize,
    limit: usize,
}

impl AstBudget {
    pub(super) fn new(limit: usize) -> Self {
        Self { used: 0, limit }
    }

    pub(super) fn used(&self) -> usize {
        self.used
    }

    #[inline]
    fn charge(&mut self, bytes: usize) -> Result<(), &'static str> {
        let next = self.used.saturating_add(bytes);
        if next > self.limit {
            self.used = next;
            return Err(BUDGET_EXCEEDED_ERR);
        }
        self.used = next;
        Ok(())
    }

    #[inline]
    fn charge_string(&mut self, len: usize) -> Result<(), &'static str> {
        if len == 0 {
            return Ok(());
        }
        self.charge(HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(len))
    }

    #[inline]
    fn charge_map_bucket(&mut self, new_len: usize) -> Result<(), &'static str> {
        if new_len == 1 || (new_len - 1).is_multiple_of(BTREE_MIN_FILL_ENTRIES) {
            self.charge(BTREE_NODE_BYTES)?;
        }
        Ok(())
    }
}

/// Estimates heap + inline memory occupied by an already-constructed `serde_json::Value` AST using
/// the same conservative BTreeMap/Vec/String model as [`AstBudget`].
#[cfg(test)]
pub(super) fn estimate_value_heap_bytes(root: &Value) -> usize {
    let mut total = VALUE_SLOT_BYTES;
    let mut stack: Vec<&Value> = vec![root];

    while let Some(value) = stack.pop() {
        match value {
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
            Value::String(s) => {
                if !s.is_empty() || s.capacity() > 0 {
                    total = total
                        .saturating_add(HEAP_ALLOC_OVERHEAD_BYTES)
                        .saturating_add(s.capacity().max(s.len()));
                }
            }
            Value::Array(items) => {
                if !items.is_empty() || items.capacity() > 0 {
                    let slots = items.capacity().max(items.len());
                    total = total
                        .saturating_add(HEAP_ALLOC_OVERHEAD_BYTES)
                        .saturating_add(slots.saturating_mul(VALUE_SLOT_BYTES));
                }
                for item in items {
                    stack.push(item);
                }
            }
            Value::Object(map) => {
                if !map.is_empty() {
                    let buckets = map.len().div_ceil(BTREE_MIN_FILL_ENTRIES);
                    total = total.saturating_add(buckets.saturating_mul(BTREE_NODE_BYTES));
                    for (k, v) in map {
                        if !k.is_empty() || k.capacity() > 0 {
                            total = total
                                .saturating_add(HEAP_ALLOC_OVERHEAD_BYTES)
                                .saturating_add(k.capacity().max(k.len()));
                        }
                        stack.push(v);
                    }
                }
            }
        }
    }

    total
}

fn is_strict_base64_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'=' || b == b'-' || b == b'_'
}

/// Returns the byte offset of the `,` separating the `data:<media-type>;base64,` header from the
/// base64 payload when `s` begins with a supported inline media data URI header.
fn base64_data_uri_comma(s: &str) -> Option<usize> {
    let prefix = s.get(..128).unwrap_or(s);
    if !prefix.starts_with("data:") {
        return None;
    }
    let comma = prefix.find(',')?;
    let header = &prefix[5..comma];
    let is_media = header.contains(";base64")
        && (header.starts_with("image/")
            || header.starts_with("audio/")
            || header.starts_with("video/")
            || header.starts_with("application/octet-stream")
            || header.starts_with("application/pdf"));
    is_media.then_some(comma)
}

/// Returns `true` when `payload` is a MIME-wrapped multiline base64 body (lines of base64
/// characters separated by `\r`/`\n`, no spaces or punctuation, with every non-final line at least
/// 60 bytes and total base64 content at least `MIN_INLINE_MEDIA_BLOB_BYTES`).
fn is_multiline_base64_payload(payload: &str) -> bool {
    if !looks_like_base64_blob(payload) {
        return false;
    }
    let mut non_empty_lines = payload.lines().filter(|l| !l.is_empty()).peekable();
    let mut total_b64_bytes = 0usize;
    while let Some(line) = non_empty_lines.next() {
        let is_last = non_empty_lines.peek().is_none();
        if !is_last && line.len() < 60 {
            return false;
        }
        total_b64_bytes += line.len();
    }
    total_b64_bytes >= MIN_INLINE_MEDIA_BLOB_BYTES
}

/// Replaces a large base64 data URI (e.g. `data:image/png;base64,...`) or a large raw base64 blob
/// stored under a binary media field (`data`, `image_base64`, `b64_json`) with a compact
/// placeholder during budgeted deserialization.
///
/// If a base64 data URI is followed by non-base64 user text (for example
/// `data:image/png;base64,<20 KB> error: please fix the login bug`), only the base64 URI span is
/// replaced so the trailing user text is preserved verbatim.
fn replace_inline_media_blob(s: &str, in_binary_data_field: bool) -> Option<String> {
    if s.len() < MIN_INLINE_MEDIA_BLOB_BYTES {
        return None;
    }
    if let Some(comma) = base64_data_uri_comma(s) {
        let payload = &s[comma + 1..];
        let span_end = payload
            .as_bytes()
            .iter()
            .position(|&b| !is_strict_base64_byte(b))
            .unwrap_or(payload.len());

        let uri_len = comma + 1 + span_end;
        if span_end == payload.len() || payload[span_end..].bytes().all(|b| b.is_ascii_whitespace())
        {
            if uri_len >= MIN_INLINE_MEDIA_BLOB_BYTES {
                return Some(media_blob_placeholder(s.len()));
            }
            return None;
        }

        if span_end >= MIN_INLINE_MEDIA_BLOB_BYTES {
            let placeholder = media_blob_placeholder(uri_len);
            let rest = &s[uri_len..];
            let mut out = String::with_capacity(placeholder.len() + rest.len());
            out.push_str(&placeholder);
            out.push_str(rest);
            return Some(out);
        }

        if is_multiline_base64_payload(payload) {
            return Some(media_blob_placeholder(s.len()));
        }

        return None;
    }
    if in_binary_data_field && looks_like_base64_blob(s) {
        return Some(media_blob_placeholder(s.len()));
    }
    None
}

fn is_binary_media_key(key: &str) -> bool {
    matches!(
        key,
        "data" | "b64_json" | "image_base64" | "inline_data_b64"
    )
}

fn looks_like_base64_blob(s: &str) -> bool {
    !s.is_empty()
        && s.as_bytes()
            .iter()
            .all(|&b| is_strict_base64_byte(b) || b == b'\n' || b == b'\r')
}

fn media_blob_placeholder(orig_len: usize) -> String {
    format!("[omitted-media-blob:{orig_len}B]")
}

/// Outcome of parsing a single JSON element with non-fatal budget enforcement.
///
/// When `OverBudget` is returned, the deserializer has already drained the remainder of the
/// element cleanly via `IgnoredAny` so the parent `SeqAccess` / `MapAccess` stays synchronized at
/// the next sibling token.
pub(super) enum ElementOutcome {
    Parsed(Value),
    OverBudget,
}

/// Budgeted `DeserializeSeed` for map keys that returns `Ok(None)` instead of propagating a fatal
/// serde error when the key exceeds the AST memory budget.
struct SoftBudgetedKeySeed<'a> {
    budget: &'a mut AstBudget,
}

impl<'de> DeserializeSeed<'de> for SoftBudgetedKeySeed<'_> {
    type Value = Option<String>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for SoftBudgetedKeySeed<'_> {
    type Value = Option<String>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object key")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if self.budget.charge_string(v.len()).is_err() {
            return Ok(None);
        }
        Ok(Some(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if self
            .budget
            .charge_string(v.capacity().max(v.len()))
            .is_err()
        {
            return Ok(None);
        }
        Ok(Some(v))
    }
}

/// Budgeted `DeserializeSeed` for `serde_json::Value` that charges heap costs incrementally during
/// deserialization.
///
/// When the byte/node budget is exceeded, it drops any partially constructed AST immediately and
/// drains the remaining tokens of the current value via `IgnoredAny` (without allocating),
/// returning `Ok(ElementOutcome::OverBudget)` so callers can skip only the offending element
/// without aborting the surrounding JSON array or object. Note that `serde_json`'s built-in
/// recursion depth limit (~128 levels) still aborts the surrounding parse (matching `main`), even
/// when `IgnoredAny` is draining nested tokens.
pub(super) struct BudgetedValueSeed<'a> {
    budget: &'a mut AstBudget,
    depth: usize,
    in_binary_data_field: bool,
}

impl<'a> BudgetedValueSeed<'a> {
    pub(super) fn new(budget: &'a mut AstBudget) -> Self {
        Self {
            budget,
            depth: 0,
            in_binary_data_field: false,
        }
    }

    fn nested(&mut self, in_binary_data_field: bool) -> Option<BudgetedValueSeed<'_>> {
        let next_depth = self.depth.saturating_add(1);
        if next_depth > MAX_JSON_DEPTH {
            return None;
        }
        Some(BudgetedValueSeed {
            budget: self.budget,
            depth: next_depth,
            in_binary_data_field,
        })
    }
}

impl<'de> DeserializeSeed<'de> for BudgetedValueSeed<'_> {
    type Value = ElementOutcome;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for BudgetedValueSeed<'_> {
    type Value = ElementOutcome;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value within AST memory budget")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        Ok(ElementOutcome::Parsed(Value::Bool(v)))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(ElementOutcome::Parsed(Value::Number(Number::from(v))))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(ElementOutcome::Parsed(Value::Number(Number::from(v))))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> {
        Ok(ElementOutcome::Parsed(
            Number::from_f64(v).map_or(Value::Null, Value::Number),
        ))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if let Some(replaced) = replace_inline_media_blob(v, self.in_binary_data_field) {
            if self.budget.charge_string(replaced.len()).is_err() {
                return Ok(ElementOutcome::OverBudget);
            }
            return Ok(ElementOutcome::Parsed(Value::String(replaced)));
        }
        if self.budget.charge_string(v.len()).is_err() {
            return Ok(ElementOutcome::OverBudget);
        }
        Ok(ElementOutcome::Parsed(Value::String(v.to_owned())))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        if let Some(replaced) = replace_inline_media_blob(&v, self.in_binary_data_field) {
            drop(v);
            if self
                .budget
                .charge_string(replaced.capacity().max(replaced.len()))
                .is_err()
            {
                return Ok(ElementOutcome::OverBudget);
            }
            return Ok(ElementOutcome::Parsed(Value::String(replaced)));
        }
        if self
            .budget
            .charge_string(v.capacity().max(v.len()))
            .is_err()
        {
            drop(v);
            return Ok(ElementOutcome::OverBudget);
        }
        Ok(ElementOutcome::Parsed(Value::String(v)))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(ElementOutcome::Parsed(Value::Null))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(ElementOutcome::Parsed(Value::Null))
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        self.deserialize(deserializer)
    }

    fn visit_seq<A>(mut self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut vec: Vec<Value> = Vec::new();
        let mut exceeded = false;

        loop {
            if exceeded {
                if seq.next_element::<IgnoredAny>()?.is_none() {
                    break;
                }
                continue;
            }

            let Some(seed) = self.nested(false) else {
                vec = Vec::new();
                exceeded = true;
                continue;
            };

            match seq.next_element_seed(seed)? {
                None => break,
                Some(ElementOutcome::OverBudget) => {
                    vec = Vec::new();
                    exceeded = true;
                }
                Some(ElementOutcome::Parsed(elem)) => {
                    let prev_cap = vec.capacity();
                    if vec.len() == prev_cap {
                        let next_cap = if prev_cap == 0 {
                            4
                        } else {
                            prev_cap.saturating_mul(2)
                        };
                        let overhead = if prev_cap == 0 {
                            HEAP_ALLOC_OVERHEAD_BYTES
                        } else {
                            0
                        };
                        let delta = next_cap
                            .saturating_sub(prev_cap)
                            .saturating_mul(VALUE_SLOT_BYTES)
                            .saturating_add(overhead);
                        if self.budget.charge(delta).is_err() {
                            drop(elem);
                            vec = Vec::new();
                            exceeded = true;
                            continue;
                        }
                    }
                    vec.push(elem);
                    let actual_cap = vec.capacity();
                    if actual_cap > prev_cap {
                        let predicted_cap = if prev_cap == 0 {
                            4
                        } else {
                            prev_cap.saturating_mul(2)
                        };
                        if actual_cap > predicted_cap {
                            let extra = actual_cap
                                .saturating_sub(predicted_cap)
                                .saturating_mul(VALUE_SLOT_BYTES);
                            if self.budget.charge(extra).is_err() {
                                vec = Vec::new();
                                exceeded = true;
                            }
                        }
                    }
                }
            }
        }

        if exceeded {
            Ok(ElementOutcome::OverBudget)
        } else {
            Ok(ElementOutcome::Parsed(Value::Array(vec)))
        }
    }

    fn visit_map<A>(mut self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut values = Map::new();
        let mut exceeded = false;

        loop {
            if exceeded {
                if map.next_entry::<IgnoredAny, IgnoredAny>()?.is_none() {
                    break;
                }
                continue;
            }

            let key = match map.next_key_seed(SoftBudgetedKeySeed {
                budget: self.budget,
            })? {
                None => break,
                Some(None) => {
                    // Key exceeded budget: drain its value and the rest of this object.
                    let _ = map.next_value::<IgnoredAny>()?;
                    values = Map::new();
                    exceeded = true;
                    continue;
                }
                Some(Some(k)) => k,
            };

            let next_len = values.len() + 1;
            if self.budget.charge_map_bucket(next_len).is_err() {
                let _ = map.next_value::<IgnoredAny>()?;
                values = Map::new();
                exceeded = true;
                continue;
            }

            let is_binary_field = is_binary_media_key(&key);
            let Some(seed) = self.nested(is_binary_field) else {
                let _ = map.next_value::<IgnoredAny>()?;
                values = Map::new();
                exceeded = true;
                continue;
            };

            match map.next_value_seed(seed)? {
                ElementOutcome::Parsed(val) => {
                    values.insert(key, val);
                }
                ElementOutcome::OverBudget => {
                    values = Map::new();
                    exceeded = true;
                }
            }
        }

        if exceeded {
            Ok(ElementOutcome::OverBudget)
        } else {
            Ok(ElementOutcome::Parsed(Value::Object(values)))
        }
    }
}

/// Parses a single JSON value from `input` while strictly bounding peak AST memory to
/// `max_ast_bytes`. Drops partial AST and skips remaining tokens immediately when over budget.
pub(super) fn parse_value_budgeted(
    input: &str,
    max_ast_bytes: usize,
) -> Result<(Value, usize), String> {
    if max_ast_bytes < VALUE_SLOT_BYTES {
        return Err(BUDGET_EXCEEDED_ERR.to_owned());
    }
    let mut budget = AstBudget::new(max_ast_bytes);
    budget.charge(VALUE_SLOT_BYTES).map_err(str::to_owned)?;
    let mut de = serde_json::Deserializer::from_str(input);
    let outcome = BudgetedValueSeed::new(&mut budget)
        .deserialize(&mut de)
        .map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    match outcome {
        ElementOutcome::Parsed(val) => Ok((val, budget.used())),
        ElementOutcome::OverBudget => Err(BUDGET_EXCEEDED_ERR.to_owned()),
    }
}

/// Bounded ring buffer of parsed transcript messages tracking record count, AST byte usage, and
/// the index after the most recent skipped record so stale live state prior to a skipped record is
/// never written as current.
pub(super) struct BoundedMessageRing {
    ring: VecDeque<(Value, usize)>,
    retained_ast_bytes: usize,
    max_records: usize,
    max_ast_bytes: usize,
    live_state_valid_from: usize,
    skipped_count: usize,
}

impl BoundedMessageRing {
    pub(super) fn new(max_records: usize, max_ast_bytes: usize) -> Self {
        Self {
            ring: VecDeque::with_capacity(max_records.min(128)),
            retained_ast_bytes: 0,
            max_records,
            max_ast_bytes,
            live_state_valid_from: 0,
            skipped_count: 0,
        }
    }

    /// Marks that a record at the current stream position was skipped (oversized, malformed,
    /// invalid UTF-8, or AST-budget-exceeded), invalidating all earlier retained entries as
    /// live-state candidates.
    pub(super) fn record_skipped(&mut self) {
        self.live_state_valid_from = self.ring.len();
        self.skipped_count = self.skipped_count.saturating_add(1);
    }

    pub(super) fn push(&mut self, value: Value, ast_bytes: usize) {
        if self.max_records == 0 || self.max_ast_bytes == 0 || ast_bytes > self.max_ast_bytes {
            self.record_skipped();
            return;
        }

        self.retained_ast_bytes = self.retained_ast_bytes.saturating_add(ast_bytes);
        self.ring.push_back((value, ast_bytes));

        while self.ring.len() > self.max_records
            || (self.retained_ast_bytes > self.max_ast_bytes && self.ring.len() > 1)
        {
            if let Some((_, evicted_bytes)) = self.ring.pop_front() {
                self.retained_ast_bytes = self.retained_ast_bytes.saturating_sub(evicted_bytes);
                self.live_state_valid_from = self.live_state_valid_from.saturating_sub(1);
            }
        }
    }

    pub(super) fn into_parts(self) -> (Vec<Value>, usize) {
        let valid_from = self.live_state_valid_from;
        let messages = self.ring.into_iter().map(|(val, _)| val).collect();
        (messages, valid_from)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    pub(super) fn had_skipped(&self) -> bool {
        self.skipped_count > 0
    }
}

/// Result of parsing a hook stdin JSON payload in a single streaming pass without constructing an
/// unbounded full JSON AST.
#[derive(Default)]
pub(super) struct ParsedHookStdin {
    pub(super) session_id: Option<String>,
    pub(super) transcript_path: Option<String>,
    pub(super) cwd: Option<String>,
    pub(super) inline_messages: Vec<Value>,
    pub(super) live_state_valid_from: usize,
}

impl ParsedHookStdin {
    fn empty() -> Self {
        Self::default()
    }

    fn has_any_metadata(&self) -> bool {
        self.session_id.is_some() || self.transcript_path.is_some() || self.cwd.is_some()
    }
}

/// Streams a JSON array of messages directly into `ring`, bounding every element's AST during
/// deserialization. When a single element exceeds `max_record_ast_bytes`, it is drained via
/// `IgnoredAny`, `ring.record_skipped()` is called, and streaming continues with subsequent
/// elements so one oversized element never discards the rest of the array or sibling fields.
struct StreamingMessageArraySeed<'a> {
    ring: &'a mut BoundedMessageRing,
    max_record_ast_bytes: usize,
}

impl<'de> DeserializeSeed<'de> for StreamingMessageArraySeed<'_> {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StreamingMessageArraySeed<'_> {
    /// Returns `true` when the value was a JSON array (even if empty).
    type Value = bool;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON array of transcript messages")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        loop {
            let mut elem_budget = AstBudget::new(self.max_record_ast_bytes);
            if elem_budget.charge(VALUE_SLOT_BYTES).is_err() {
                if seq.next_element::<IgnoredAny>()?.is_some() {
                    self.ring.record_skipped();
                    continue;
                }
                return Ok(true);
            }
            match seq.next_element_seed(BudgetedValueSeed::new(&mut elem_budget))? {
                Some(ElementOutcome::Parsed(val)) => {
                    let cost = elem_budget.used();
                    self.ring.push(val, cost);
                }
                Some(ElementOutcome::OverBudget) => {
                    self.ring.record_skipped();
                }
                None => return Ok(true),
            }
        }
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(false)
    }
}

/// Zero-allocation map key classifier for `request` sub-objects.
enum RequestKey {
    Contents,
    Other,
}

impl<'de> Deserialize<'de> for RequestKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        struct KeyVisitor;
        impl Visitor<'_> for KeyVisitor {
            type Value = RequestKey;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object key")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(if v == "contents" {
                    RequestKey::Contents
                } else {
                    RequestKey::Other
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

/// Streaming visitor for a nested `request` object looking for `request.contents: [...]`.
struct RequestContentsSeed<'a> {
    ring: &'a mut BoundedMessageRing,
    max_record_ast_bytes: usize,
}

impl<'de> DeserializeSeed<'de> for RequestContentsSeed<'_> {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for RequestContentsSeed<'_> {
    type Value = bool;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object possibly containing a contents array")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut found = false;
        while let Some(key) = map.next_key::<RequestKey>()? {
            if !found && matches!(key, RequestKey::Contents) {
                found = map.next_value_seed(StreamingMessageArraySeed {
                    ring: self.ring,
                    max_record_ast_bytes: self.max_record_ast_bytes,
                })?;
            } else {
                let _ = map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(found)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(false)
    }
    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(false)
    }
}

/// Optional bounded string extractor that skips non-string JSON values without allocating them.
struct OptionalStringSeed;

impl<'de> DeserializeSeed<'de> for OptionalStringSeed {
    type Value = Option<String>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptionalStringSeed {
    type Value = Option<String>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an optional JSON string")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        let trimmed = v.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_HOOK_METADATA_STRING_BYTES {
            Ok(None)
        } else {
            Ok(Some(trimmed.to_owned()))
        }
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }
    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

/// Zero-allocation map key classifier for hook stdin objects.
enum HookStdinKey {
    SessionId(usize),
    TranscriptPath(usize),
    Cwd,
    Messages(usize),
    Request,
    Other,
}

impl<'de> Deserialize<'de> for HookStdinKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        struct KeyVisitor;
        impl Visitor<'_> for KeyVisitor {
            type Value = HookStdinKey;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a hook stdin JSON key")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(match v {
                    "thread_id" => HookStdinKey::SessionId(0),
                    "threadId" => HookStdinKey::SessionId(1),
                    "session_id" => HookStdinKey::SessionId(2),
                    "sessionId" => HookStdinKey::SessionId(3),
                    "conversation_id" => HookStdinKey::SessionId(4),
                    "conversationId" => HookStdinKey::SessionId(5),
                    "transcript_path" => HookStdinKey::TranscriptPath(0),
                    "transcriptPath" => HookStdinKey::TranscriptPath(1),
                    "cwd" => HookStdinKey::Cwd,
                    "messages" => HookStdinKey::Messages(0),
                    "contents" => HookStdinKey::Messages(1),
                    "turns" => HookStdinKey::Messages(2),
                    "steps" => HookStdinKey::Messages(3),
                    "events" => HookStdinKey::Messages(4),
                    "request" => HookStdinKey::Request,
                    _ => HookStdinKey::Other,
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

fn inline_messages_key_priority(key: &str) -> Option<usize> {
    match key {
        "messages" => Some(0),
        "contents" => Some(1),
        "turns" => Some(2),
        "steps" => Some(3),
        "events" => Some(4),
        _ => None,
    }
}

/// Partial hook stdin metadata captured incrementally during streaming deserialization so that if
/// the stream later hits the raw-byte limit (e.g. an oversized trailing field), already-parsed
/// `session_id`, `transcript_path`, and `cwd` metadata are preserved.
#[derive(Default)]
struct HookStdinPartialMeta {
    session_id: Option<(usize, String)>,
    transcript_path: Option<(usize, String)>,
    cwd: Option<String>,
}

impl HookStdinPartialMeta {
    fn into_parsed_meta_only(self) -> ParsedHookStdin {
        ParsedHookStdin {
            session_id: self.session_id.map(|(_, v)| v),
            transcript_path: self.transcript_path.map(|(_, v)| v),
            cwd: self.cwd,
            inline_messages: Vec::new(),
            live_state_valid_from: 0,
        }
    }
}

/// Streams a hook stdin JSON value (`[...]` or `{...}`) with strict memory bounds.
struct HookStdinSeed<'a> {
    max_records: usize,
    max_ast_bytes: usize,
    parse_inline_messages: bool,
    partial_meta: &'a mut HookStdinPartialMeta,
}

impl<'de> DeserializeSeed<'de> for HookStdinSeed<'_> {
    type Value = ParsedHookStdin;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for HookStdinSeed<'_> {
    type Value = ParsedHookStdin;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("hook stdin JSON payload")
    }

    fn visit_seq<A>(self, seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut out = ParsedHookStdin::empty();
        if self.parse_inline_messages {
            let mut ring = BoundedMessageRing::new(self.max_records, self.max_ast_bytes);
            StreamingMessageArraySeed {
                ring: &mut ring,
                max_record_ast_bytes: self.max_ast_bytes,
            }
            .visit_seq(seq)?;
            let (msgs, valid_from) = ring.into_parts();
            out.inline_messages = msgs;
            out.live_state_valid_from = valid_from;
        } else {
            let mut seq = seq;
            while seq.next_element::<IgnoredAny>()?.is_some() {}
        }
        Ok(out)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut best_msg_priority: Option<usize> = None;
        let mut best_ring: Option<BoundedMessageRing> = None;
        let mut request_ring: Option<BoundedMessageRing> = None;

        while let Some(key) = map.next_key::<HookStdinKey>()? {
            match key {
                HookStdinKey::SessionId(prio) => {
                    if let Some(val) = map.next_value_seed(OptionalStringSeed)?
                        && self
                            .partial_meta
                            .session_id
                            .as_ref()
                            .is_none_or(|(p, _)| prio < *p)
                    {
                        self.partial_meta.session_id = Some((prio, val));
                    }
                }
                HookStdinKey::TranscriptPath(prio) => {
                    if let Some(val) = map.next_value_seed(OptionalStringSeed)?
                        && self
                            .partial_meta
                            .transcript_path
                            .as_ref()
                            .is_none_or(|(p, _)| prio < *p)
                    {
                        self.partial_meta.transcript_path = Some((prio, val));
                        // Once a transcript file path is known, inline messages are unused: drop
                        // any previously streamed inline ring immediately.
                        best_ring = None;
                        request_ring = None;
                    }
                }
                HookStdinKey::Cwd => {
                    if let Some(val) = map.next_value_seed(OptionalStringSeed)? {
                        self.partial_meta.cwd = Some(val);
                    }
                }
                HookStdinKey::Messages(prio)
                    if self.parse_inline_messages
                        && self.partial_meta.transcript_path.is_none()
                        && best_msg_priority.is_none_or(|best| prio < best) =>
                {
                    let mut candidate_ring =
                        BoundedMessageRing::new(self.max_records, self.max_ast_bytes);
                    let is_array = map.next_value_seed(StreamingMessageArraySeed {
                        ring: &mut candidate_ring,
                        max_record_ast_bytes: self.max_ast_bytes,
                    })?;
                    if is_array {
                        request_ring = None;
                        best_msg_priority = Some(prio);
                        best_ring = Some(candidate_ring);
                    }
                }
                HookStdinKey::Request
                    if self.parse_inline_messages
                        && self.partial_meta.transcript_path.is_none()
                        && best_ring.is_none() =>
                {
                    let mut candidate_ring =
                        BoundedMessageRing::new(self.max_records, self.max_ast_bytes);
                    let found = map.next_value_seed(RequestContentsSeed {
                        ring: &mut candidate_ring,
                        max_record_ast_bytes: self.max_ast_bytes,
                    })?;
                    if found {
                        request_ring = Some(candidate_ring);
                    }
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        let (inline_messages, live_state_valid_from) =
            if self.partial_meta.transcript_path.is_some() {
                (Vec::new(), 0)
            } else {
                match best_ring.or(request_ring) {
                    Some(ring) => ring.into_parts(),
                    None => (Vec::new(), 0),
                }
            };

        Ok(ParsedHookStdin {
            session_id: self.partial_meta.session_id.take().map(|(_, v)| v),
            transcript_path: self.partial_meta.transcript_path.take().map(|(_, v)| v),
            cwd: self.partial_meta.cwd.take(),
            inline_messages,
            live_state_valid_from,
        })
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(ParsedHookStdin::empty())
    }
    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(ParsedHookStdin::empty())
    }
    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(ParsedHookStdin::empty())
    }
    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(ParsedHookStdin::empty())
    }
    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(ParsedHookStdin::empty())
    }
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(ParsedHookStdin::empty())
    }
}

/// Error message emitted when hook stdin exceeds its maximum byte cap.
const STDIN_LIMIT_EXCEEDED_ERR: &str = "stdin exceeded maximum byte limit";

/// Reader wrapper that errors cleanly if the stream exceeds `max_bytes` without buffering the
/// whole input in memory.
struct BoundedLimitReader<R> {
    inner: R,
    read_bytes: u64,
    max_bytes: u64,
}

impl<R: Read> BoundedLimitReader<R> {
    fn new(inner: R, max_bytes: u64) -> Self {
        Self {
            inner,
            read_bytes: 0,
            max_bytes,
        }
    }
}

impl<R: Read> Read for BoundedLimitReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read_bytes = self.read_bytes.saturating_add(n as u64);
        if self.read_bytes > self.max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                STDIN_LIMIT_EXCEEDED_ERR,
            ));
        }
        Ok(n)
    }
}

/// Parses hook stdin JSON directly from `reader` with strict raw-byte and AST memory bounds.
///
/// Returns `Ok(None)` when the stream is empty or whitespace-only, `Ok(Some(parsed))` on valid
/// JSON within limits (or when the byte cap is exceeded AFTER valid metadata such as
/// `transcript_path` / `session_id` has already been parsed), and `Err(...)` when malformed or
/// oversized before any metadata could be extracted.
pub(super) fn parse_hook_stdin_reader_budgeted<R: Read>(
    reader: R,
    max_bytes: u64,
    max_records: usize,
    max_ast_bytes: usize,
    parse_inline_messages: bool,
) -> Result<Option<ParsedHookStdin>, String> {
    let mut buf_reader =
        BufReader::with_capacity(64 * 1024, BoundedLimitReader::new(reader, max_bytes));

    // Skip leading ASCII whitespace to distinguish empty/whitespace stdin from malformed JSON.
    loop {
        let buf = buf_reader.fill_buf().map_err(|e| e.to_string())?;
        if buf.is_empty() {
            return Ok(None);
        }
        if let Some(non_ws) = buf.iter().position(|b| !b.is_ascii_whitespace()) {
            buf_reader.consume(non_ws);
            break;
        }
        let len = buf.len();
        buf_reader.consume(len);
    }

    let mut partial_meta = HookStdinPartialMeta::default();
    let mut de = serde_json::Deserializer::from_reader(buf_reader);
    match (HookStdinSeed {
        max_records,
        max_ast_bytes,
        parse_inline_messages,
        partial_meta: &mut partial_meta,
    })
    .deserialize(&mut de)
    {
        Ok(parsed) => {
            if let Err(err) = de.end() {
                if err.to_string().contains(STDIN_LIMIT_EXCEEDED_ERR) && parsed.has_any_metadata() {
                    return Ok(Some(parsed));
                }
                return Err(err.to_string());
            }
            Ok(Some(parsed))
        }
        Err(err) => {
            let msg = err.to_string();
            if msg.contains(STDIN_LIMIT_EXCEEDED_ERR) {
                let recovered = partial_meta.into_parsed_meta_only();
                if recovered.has_any_metadata() {
                    return Ok(Some(recovered));
                }
            }
            Err(msg)
        }
    }
}

/// Outcome of streaming a single JSON document (array or object) from a transcript file.
pub(super) enum StreamedDocumentOutcome {
    /// Successfully extracted a bounded list of messages (`messages`, `live_state_valid_from`).
    Messages(Vec<Value>, usize),
    /// The input was a valid single JSON object without a known message-array container (e.g.
    /// standalone single-message JSON file).
    SingleObject(Value),
    /// Valid JSON, but not an object or array with messages (empty result).
    Empty,
    /// Not a single valid JSON document (e.g. JSONL with multiple lines) — caller should try
    /// JSONL parsing.
    NotSingleJson,
    /// Exceeded AST memory budget during streaming deserialization.
    BudgetExceeded,
}

/// Zero-allocation map key classifier used in `StreamingTranscriptSeed::visit_map` once
/// `fallback_obj` has been dropped, so huge unknown top-level keys never allocate.
enum TranscriptContainerKey {
    Messages(usize),
    Request,
    Other,
}

impl<'de> Deserialize<'de> for TranscriptContainerKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        struct KeyVisitor;
        impl Visitor<'_> for KeyVisitor {
            type Value = TranscriptContainerKey;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a transcript JSON object key")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                if let Some(prio) = inline_messages_key_priority(v) {
                    Ok(TranscriptContainerKey::Messages(prio))
                } else if v == "request" {
                    Ok(TranscriptContainerKey::Request)
                } else {
                    Ok(TranscriptContainerKey::Other)
                }
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

/// Streaming visitor for a whole-file JSON transcript (`[...]` or `{"messages": [...]}` /
/// `{"contents": [...]}` / `{"turns": [...]}` / `{"steps": [...]}` / `{"events": [...]}` /
/// `{"request": {"contents": [...]}}` / standalone `{...}` message).
struct StreamingTranscriptSeed {
    max_records: usize,
    max_ast_bytes: usize,
}

impl<'de> DeserializeSeed<'de> for StreamingTranscriptSeed {
    type Value = StreamedDocumentOutcome;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StreamingTranscriptSeed {
    type Value = StreamedDocumentOutcome;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON array or object transcript")
    }

    fn visit_seq<A>(self, seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut ring = BoundedMessageRing::new(self.max_records, self.max_ast_bytes);
        StreamingMessageArraySeed {
            ring: &mut ring,
            max_record_ast_bytes: self.max_ast_bytes,
        }
        .visit_seq(seq)?;
        let (msgs, valid_from) = ring.into_parts();
        Ok(StreamedDocumentOutcome::Messages(msgs, valid_from))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut best_msg_priority: Option<usize> = None;
        let mut best_ring: Option<BoundedMessageRing> = None;
        let mut request_ring: Option<BoundedMessageRing> = None;
        let mut saw_empty_container = false;

        // If the object turns out to be a standalone single message (no non-empty message-array
        // container), retain its fields in `fallback_obj` under the AST budget. Drop
        // `fallback_obj` as soon as a non-empty (or element-skipping) message-array container is
        // found, or if `fallback_obj` itself exceeds the AST budget.
        let mut fallback_obj: Option<Map<String, Value>> = Some(Map::new());
        let mut fallback_budget = AstBudget::new(self.max_ast_bytes);
        let _ = fallback_budget.charge(VALUE_SLOT_BYTES);
        let mut fallback_exceeded = false;

        loop {
            if fallback_obj.is_some() {
                let key = match map.next_key_seed(SoftBudgetedKeySeed {
                    budget: &mut fallback_budget,
                })? {
                    None => break,
                    Some(None) => {
                        // Key exceeded fallback budget: drop `fallback_obj` and drain its value,
                        // while still allowing a subsequent `messages`/`contents` key to succeed.
                        fallback_obj = None;
                        fallback_exceeded = true;
                        let _ = map.next_value::<IgnoredAny>()?;
                        continue;
                    }
                    Some(Some(k)) => k,
                };

                if let Some(prio) = inline_messages_key_priority(&key)
                    && best_msg_priority.is_none_or(|best| prio < best)
                {
                    let mut candidate_ring =
                        BoundedMessageRing::new(self.max_records, self.max_ast_bytes);
                    let is_array = map.next_value_seed(StreamingMessageArraySeed {
                        ring: &mut candidate_ring,
                        max_record_ast_bytes: self.max_ast_bytes,
                    })?;
                    if is_array {
                        if !candidate_ring.is_empty() || candidate_ring.had_skipped() {
                            fallback_obj = None;
                            request_ring = None;
                            best_msg_priority = Some(prio);
                            best_ring = Some(candidate_ring);
                        } else {
                            // Empty array (e.g. `{"role":"user","content":"...","events":[]}`):
                            // keep `fallback_obj` alive so a standalone message with an empty
                            // `events`/`steps`/`turns` array still produces a turn.
                            saw_empty_container = true;
                        }
                    }
                } else if key == "request" && best_msg_priority.is_none() {
                    let mut candidate_ring =
                        BoundedMessageRing::new(self.max_records, self.max_ast_bytes);
                    let found = map.next_value_seed(RequestContentsSeed {
                        ring: &mut candidate_ring,
                        max_record_ast_bytes: self.max_ast_bytes,
                    })?;
                    if found {
                        if !candidate_ring.is_empty() || candidate_ring.had_skipped() {
                            fallback_obj = None;
                            request_ring = Some(candidate_ring);
                        } else {
                            saw_empty_container = true;
                        }
                    }
                } else if let Some(ref mut obj) = fallback_obj {
                    let next_len = obj.len() + 1;
                    if fallback_budget.charge_map_bucket(next_len).is_err() {
                        fallback_obj = None;
                        fallback_exceeded = true;
                        let _ = map.next_value::<IgnoredAny>()?;
                        continue;
                    }
                    let is_binary_field = is_binary_media_key(&key);
                    let seed = BudgetedValueSeed {
                        budget: &mut fallback_budget,
                        depth: 0,
                        in_binary_data_field: is_binary_field,
                    };
                    match map.next_value_seed(seed)? {
                        ElementOutcome::Parsed(val) => {
                            obj.insert(key, val);
                        }
                        ElementOutcome::OverBudget => {
                            fallback_obj = None;
                            fallback_exceeded = true;
                        }
                    }
                }
            } else {
                let Some(key) = map.next_key::<TranscriptContainerKey>()? else {
                    break;
                };
                match key {
                    TranscriptContainerKey::Messages(prio)
                        if best_msg_priority.is_none_or(|best| prio < best) =>
                    {
                        let mut candidate_ring =
                            BoundedMessageRing::new(self.max_records, self.max_ast_bytes);
                        let is_array = map.next_value_seed(StreamingMessageArraySeed {
                            ring: &mut candidate_ring,
                            max_record_ast_bytes: self.max_ast_bytes,
                        })?;
                        if is_array {
                            if !candidate_ring.is_empty() || candidate_ring.had_skipped() {
                                request_ring = None;
                                best_msg_priority = Some(prio);
                                best_ring = Some(candidate_ring);
                            } else {
                                saw_empty_container = true;
                            }
                        }
                    }
                    TranscriptContainerKey::Request if best_msg_priority.is_none() => {
                        let mut candidate_ring =
                            BoundedMessageRing::new(self.max_records, self.max_ast_bytes);
                        let found = map.next_value_seed(RequestContentsSeed {
                            ring: &mut candidate_ring,
                            max_record_ast_bytes: self.max_ast_bytes,
                        })?;
                        if found {
                            if !candidate_ring.is_empty() || candidate_ring.had_skipped() {
                                request_ring = Some(candidate_ring);
                            } else {
                                saw_empty_container = true;
                            }
                        }
                    }
                    _ => {
                        let _ = map.next_value::<IgnoredAny>()?;
                    }
                }
            }
        }

        if let Some(ring) = best_ring.or(request_ring) {
            if !ring.is_empty() {
                let (msgs, valid_from) = ring.into_parts();
                return Ok(StreamedDocumentOutcome::Messages(msgs, valid_from));
            }
            return Ok(StreamedDocumentOutcome::Empty);
        }

        if saw_empty_container {
            if let Some(obj) = fallback_obj
                && looks_like_standalone_message(&obj)
            {
                return Ok(StreamedDocumentOutcome::SingleObject(Value::Object(obj)));
            }
            return Ok(StreamedDocumentOutcome::Empty);
        }

        if let Some(obj) = fallback_obj {
            return Ok(StreamedDocumentOutcome::SingleObject(Value::Object(obj)));
        }

        if fallback_exceeded {
            return Ok(StreamedDocumentOutcome::BudgetExceeded);
        }

        Ok(StreamedDocumentOutcome::Empty)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(StreamedDocumentOutcome::Empty)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(StreamedDocumentOutcome::Empty)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(StreamedDocumentOutcome::Empty)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(StreamedDocumentOutcome::Empty)
    }
    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(StreamedDocumentOutcome::Empty)
    }
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(StreamedDocumentOutcome::Empty)
    }
}

fn looks_like_standalone_message(obj: &Map<String, Value>) -> bool {
    obj.contains_key("content")
        || obj.contains_key("parts")
        || obj.contains_key("text")
        || obj.contains_key("output")
        || obj.contains_key("message")
        || obj.contains_key("payload")
}

/// Streams a single JSON document (array or object) from `reader` with strict AST memory bounds.
///
/// Never buffers the entire raw file or constructs an unbounded AST in memory.
pub(super) fn stream_single_json_transcript<R: Read>(
    reader: R,
    max_records: usize,
    max_ast_bytes: usize,
) -> io::Result<StreamedDocumentOutcome> {
    let mut de = serde_json::Deserializer::from_reader(reader);
    let outcome = match (StreamingTranscriptSeed {
        max_records,
        max_ast_bytes,
    })
    .deserialize(&mut de)
    {
        Ok(outcome) => outcome,
        Err(err) => {
            if err.is_io() {
                return Err(io::Error::other(err));
            }
            let msg = err.to_string();
            if msg.contains(BUDGET_EXCEEDED_ERR) {
                return Ok(StreamedDocumentOutcome::BudgetExceeded);
            }
            return Ok(StreamedDocumentOutcome::NotSingleJson);
        }
    };

    if de.end().is_err() {
        // Trailing content (e.g. line 2 of a JSONL file): let caller parse as JSONL.
        return Ok(StreamedDocumentOutcome::NotSingleJson);
    }

    Ok(outcome)
}
