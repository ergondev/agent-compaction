use std::fs;
use std::path::PathBuf;

use serde_json::Value;

use agent_compaction::hooks::{
    EvictedItem, EvictionAction, HookEvent, PostCompactInput, PreEvictInput, PreEvictOutput,
};
use agent_compaction::profiles::CompactionProfile;

const DRAFT_2020_12: &str = "https://json-schema.org/draft/2020-12/schema";

fn repo_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn load_json(rel: &str) -> Value {
    let raw = fs::read_to_string(repo_path(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse JSON {rel}: {e}"))
}

fn assert_required_keys_present(schema_obj: &Value, instance: &Value, label: &str) {
    let required = schema_obj
        .get("required")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{label}: missing required array"));
    let obj = instance
        .as_object()
        .unwrap_or_else(|| panic!("{label}: serialized value must be an object"));
    for key in required {
        let name = key.as_str().expect("required key must be string");
        assert!(
            obj.contains_key(name),
            "{label}: missing required serialized key '{name}' in {obj:?}"
        );
    }
}

fn assert_properties_cover_serialized_keys(schema_obj: &Value, instance: &Value, label: &str) {
    let props = schema_obj
        .get("properties")
        .and_then(Value::as_object)
        .unwrap_or_else(|| panic!("{label}: missing properties object"));
    let obj = instance
        .as_object()
        .unwrap_or_else(|| panic!("{label}: serialized value must be an object"));
    for key in obj.keys() {
        assert!(
            props.contains_key(key),
            "{label}: serialized key '{key}' is not declared in schema properties"
        );
    }
}

#[test]
fn all_schemas_are_valid_draft_2020_12_json() {
    for rel in [
        "schemas/compaction-profile-v1.schema.json",
        "schemas/hook-contract-v1.schema.json",
        "schemas/eviction-event-v1.schema.json",
        "schemas/mcp-tools.schema.json",
    ] {
        let schema = load_json(rel);
        assert_eq!(
            schema.get("$schema").and_then(Value::as_str),
            Some(DRAFT_2020_12),
            "{rel} must declare Draft 2020-12 $schema"
        );
        assert!(
            schema.get("$id").and_then(Value::as_str).is_some(),
            "{rel} must declare $id"
        );
        assert!(
            schema.get("title").and_then(Value::as_str).is_some(),
            "{rel} must declare title"
        );
    }
}

#[test]
fn compaction_profile_fixture_matches_rust_and_schema() {
    let schema = load_json("schemas/compaction-profile-v1.schema.json");
    let raw_fixture = load_json("schemas/fixtures/compaction-profile-inbox.json");
    let profile: CompactionProfile =
        serde_json::from_value(raw_fixture).expect("deserialize compaction-profile-inbox.json");
    profile.validate().expect("inbox fixture validates");
    assert_eq!(
        Some(profile.clone()),
        CompactionProfile::builtin("inbox"),
        "fixture must match built-in inbox preset"
    );

    let reserialized = serde_json::to_value(&profile).expect("reserialize CompactionProfile");
    assert_required_keys_present(&schema, &reserialized, "CompactionProfile");
    assert_properties_cover_serialized_keys(&schema, &reserialized, "CompactionProfile");
}

#[test]
fn eviction_event_fixture_matches_rust_and_schema() {
    let schema = load_json("schemas/eviction-event-v1.schema.json");
    let raw_fixture = load_json("schemas/fixtures/eviction-event.json");
    let item: EvictedItem =
        serde_json::from_value(raw_fixture).expect("deserialize eviction-event.json");
    assert_eq!(item.index, 2);
    assert_eq!(item.action, EvictionAction::Supersede);
    assert_eq!(item.state_key.as_deref(), Some("board:status"));

    let reserialized = serde_json::to_value(&item).expect("reserialize EvictedItem");
    assert_required_keys_present(&schema, &reserialized, "EvictedItem");
    assert_properties_cover_serialized_keys(&schema, &reserialized, "EvictedItem");
}

#[test]
fn hook_contract_fixtures_match_rust_and_schema() {
    let contract_schema = load_json("schemas/hook-contract-v1.schema.json");
    let defs = contract_schema
        .get("$defs")
        .expect("hook-contract-v1.schema.json must have $defs");

    // PreEvictInput
    let pre_evict_in_raw = load_json("schemas/fixtures/pre-evict-input.json");
    let pre_evict_in: PreEvictInput =
        serde_json::from_value(pre_evict_in_raw).expect("deserialize pre-evict-input.json");
    assert_eq!(pre_evict_in.event, HookEvent::PreEvict);
    assert_eq!(pre_evict_in.evicted_items.len(), 2);
    let pre_evict_in_json = serde_json::to_value(&pre_evict_in).expect("reserialize PreEvictInput");
    assert_eq!(pre_evict_in_json["event"], "pre-evict");
    assert_required_keys_present(&defs["PreEvictInput"], &pre_evict_in_json, "PreEvictInput");
    assert_properties_cover_serialized_keys(
        &defs["PreEvictInput"],
        &pre_evict_in_json,
        "PreEvictInput",
    );

    // PreEvictOutput
    let pre_evict_out_raw = load_json("schemas/fixtures/pre-evict-output.json");
    let pre_evict_out: PreEvictOutput =
        serde_json::from_value(pre_evict_out_raw).expect("deserialize pre-evict-output.json");
    assert_eq!(pre_evict_out.veto_indices, vec![1]);
    assert_eq!(pre_evict_out.pin_summaries.len(), 1);
    assert_eq!(pre_evict_out.categorise.len(), 1);
    assert!(pre_evict_out.continue_compaction);
    let pre_evict_out_json =
        serde_json::to_value(&pre_evict_out).expect("reserialize PreEvictOutput");
    assert_properties_cover_serialized_keys(
        &defs["PreEvictOutput"],
        &pre_evict_out_json,
        "PreEvictOutput",
    );

    // Empty JSON object defaults cleanly with continue_compaction = true.
    let empty_out: PreEvictOutput = serde_json::from_str("{}").expect("empty PreEvictOutput");
    assert_eq!(empty_out, PreEvictOutput::default());
    assert!(empty_out.continue_compaction);

    // PostCompactInput
    let post_compact_in_raw = load_json("schemas/fixtures/post-compact-input.json");
    let post_compact_in: PostCompactInput =
        serde_json::from_value(post_compact_in_raw).expect("deserialize post-compact-input.json");
    assert_eq!(post_compact_in.event, HookEvent::PostCompact);
    assert_eq!(post_compact_in.evicted_items.len(), 1);
    let post_compact_in_json =
        serde_json::to_value(&post_compact_in).expect("reserialize PostCompactInput");
    assert_required_keys_present(
        &defs["PostCompactInput"],
        &post_compact_in_json,
        "PostCompactInput",
    );
    assert_properties_cover_serialized_keys(
        &defs["PostCompactInput"],
        &post_compact_in_json,
        "PostCompactInput",
    );
}
