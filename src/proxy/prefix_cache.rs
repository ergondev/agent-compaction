use std::collections::{HashMap, VecDeque};

use serde_json::Value;

use crate::adapters::WireFormat;
use crate::scoring::fnv1a_64;

/// Default maximum number of cached prefix snapshots across sessions.
pub const DEFAULT_MAX_PREFIX_SNAPSHOTS: usize = 256;

/// Cached compacted prefix for a conversation prefix fingerprint.
#[derive(Debug, Clone)]
pub struct PrefixSnapshot {
    pub original_prefix_len: usize,
    pub original_prefix_hash: u64,
    pub compacted_prefix: Vec<Value>,
}

/// In-memory prefix-cache storing compacted history snapshots by `(session_id, format)`
/// so subsequent turns splice compacted prefixes in O(prefix) without re-compacting.
#[derive(Debug)]
pub struct PrefixCache {
    max_entries: usize,
    entries: HashMap<(String, WireFormat), Vec<PrefixSnapshot>>,
    order: VecDeque<(String, WireFormat)>,
}

impl Default for PrefixCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_PREFIX_SNAPSHOTS)
    }
}

impl PrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    /// Attempts to splice a cached compacted prefix onto `messages`.
    ///
    /// Matches the longest cached prefix snapshot whose `original_prefix_len <= messages.len()`
    /// and whose fingerprint equals `fingerprint_messages(&messages[..original_prefix_len])`.
    pub fn try_splice(
        &self,
        session_id: &str,
        format: WireFormat,
        messages: &[Value],
    ) -> Option<Vec<Value>> {
        let key = (session_id.to_owned(), format);
        let snapshots = self.entries.get(&key)?;

        let mut best: Option<&PrefixSnapshot> = None;
        for snap in snapshots {
            if snap.original_prefix_len == 0 || snap.original_prefix_len > messages.len() {
                continue;
            }
            if best.is_some_and(|b| b.original_prefix_len >= snap.original_prefix_len) {
                continue;
            }
            let prefix_hash = fingerprint_messages(&messages[..snap.original_prefix_len]);
            if prefix_hash == snap.original_prefix_hash {
                best = Some(snap);
            }
        }

        let matched = best?;
        let suffix = &messages[matched.original_prefix_len..];
        let mut spliced = Vec::with_capacity(matched.compacted_prefix.len() + suffix.len());
        spliced.extend(matched.compacted_prefix.iter().cloned());
        spliced.extend(suffix.iter().cloned());
        Some(spliced)
    }

    /// Records a compacted prefix snapshot for `(session_id, format)`.
    pub fn insert(
        &mut self,
        session_id: impl Into<String>,
        format: WireFormat,
        original_prefix_len: usize,
        original_prefix_hash: u64,
        compacted_prefix: Vec<Value>,
    ) {
        if original_prefix_len == 0 {
            return;
        }
        let key = (session_id.into(), format);
        let is_new_key = !self.entries.contains_key(&key);
        let list = self.entries.entry(key.clone()).or_default();

        // Replace any existing snapshot with the same length+hash, keep at most 4 per key.
        list.retain(|s| {
            !(s.original_prefix_len == original_prefix_len
                && s.original_prefix_hash == original_prefix_hash)
        });
        list.push(PrefixSnapshot {
            original_prefix_len,
            original_prefix_hash,
            compacted_prefix,
        });
        if list.len() > 4 {
            let excess = list.len() - 4;
            list.drain(0..excess);
        }

        if is_new_key {
            self.order.push_back(key);
            while self.entries.len() > self.max_entries {
                if let Some(oldest) = self.order.pop_front() {
                    self.entries.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Computes a deterministic 64-bit FNV-1a fingerprint over a slice of JSON messages.
pub fn fingerprint_messages(messages: &[Value]) -> u64 {
    let mut acc = 0xcbf29ce484222325u64;
    for msg in messages {
        let serialized = msg.to_string();
        let h = fnv1a_64(&serialized);
        acc ^= h;
        acc = acc.wrapping_mul(0x100000001b3);
    }
    acc
}
