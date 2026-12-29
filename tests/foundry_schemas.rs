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
        "schemas/pinned-context-v1.schema.json",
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

#[test]
fn mcp_tools_schema_matches_tool_definitions() {
    let schema = load_json("schemas/mcp-tools.schema.json");
    let defs = schema
        .get("$defs")
        .expect("mcp-tools.schema.json must have $defs");
    let tools_val = agent_compaction::mcp::tool_definitions();
    let tools = tools_val
        .as_array()
        .expect("tool_definitions returns array");

    let mapping = [
        ("compact_messages", "compactMessagesInput"),
        ("supersede_live_state", "supersedeLiveStateInput"),
        ("list_profiles", "listProfilesInput"),
        ("inspect_hooks", "inspectHooksInput"),
        ("rehydrate_skills", "rehydrateSkillsInput"),
        ("pin_context", "pinContextInput"),
        ("unpin_context", "unpinContextInput"),
        ("list_pinned_context", "listPinnedContextInput"),
        ("show_pinned_context", "showPinnedContextInput"),
    ];

    let tool_names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    let expected_names: Vec<&str> = mapping.iter().map(|(n, _)| *n).collect();
    assert_eq!(tool_names, expected_names, "tool names must match schema");

    for (tool_name, def_name) in mapping {
        let tool = tools
            .iter()
            .find(|t| t["name"] == tool_name)
            .expect("tool present");
        let input_schema = &tool["inputSchema"];
        let def_schema = &defs[def_name];

        assert_eq!(
            input_schema.get("additionalProperties"),
            Some(&Value::Bool(false)),
            "{tool_name} inputSchema must set additionalProperties: false"
        );
        assert_eq!(
            def_schema.get("additionalProperties"),
            Some(&Value::Bool(false)),
            "{def_name} schema must set additionalProperties: false"
        );
        assert_eq!(
            input_schema.get("required"),
            def_schema.get("required"),
            "{tool_name} required fields must match {def_name}"
        );

        let tool_props: std::collections::BTreeSet<&str> = input_schema["properties"]
            .as_object()
            .expect("tool properties")
            .keys()
            .map(String::as_str)
            .collect();
        let def_props: std::collections::BTreeSet<&str> = def_schema["properties"]
            .as_object()
            .expect("def properties")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            tool_props, def_props,
            "{tool_name} properties must match {def_name}"
        );
    }

    // Provider enum alignment across SUPPORTED_PROVIDERS, tool_definitions(), and schema.
    let compact_tool = tools
        .iter()
        .find(|t| t["name"] == "compact_messages")
        .expect("compact_messages present");
    let tool_providers: Vec<&str> = compact_tool["inputSchema"]["properties"]["provider"]["enum"]
        .as_array()
        .expect("tool provider enum")
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();
    let schema_providers: Vec<&str> =
        defs["compactMessagesInput"]["properties"]["provider"]["enum"]
            .as_array()
            .expect("schema provider enum")
            .iter()
            .map(|v| v.as_str().expect("string"))
            .collect();
    assert_eq!(tool_providers, agent_compaction::mcp::SUPPORTED_PROVIDERS);
    assert_eq!(schema_providers, agent_compaction::mcp::SUPPORTED_PROVIDERS);

    // skillInput alignment (minLength: 1 and additionalProperties: false).
    let def_skill = &defs["skillInput"];
    assert_eq!(
        compact_tool["inputSchema"]["properties"]["active_skills"]["items"],
        *def_skill
    );
    let rehydrate_tool = tools
        .iter()
        .find(|t| t["name"] == "rehydrate_skills")
        .expect("rehydrate_skills present");
    assert_eq!(
        rehydrate_tool["inputSchema"]["properties"]["skills"]["items"],
        *def_skill
    );
}

#[test]
fn pinned_context_v1_schema_matches_rust_types() {
    use agent_compaction::{
        PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1, PINNED_CONTEXT_SCHEMA_VERSION_V1,
        PinnedContextActor, PinnedContextEventKind, PinnedContextInjectMode, PinnedContextKind,
        PinnedContextScope, PinnedContextStore, PinnedContextUpsert,
    };

    let schema = load_json("schemas/pinned-context-v1.schema.json");
    let defs = schema
        .get("$defs")
        .expect("pinned-context-v1.schema.json must have $defs");

    let dir = tempfile::tempdir().unwrap();
    let store = PinnedContextStore::new(dir.path());
    let (entry, event) = store
        .upsert(PinnedContextUpsert {
            key: "global.policy".to_owned(),
            scope: PinnedContextScope::Global,
            kind: PinnedContextKind::Directive,
            title: Some("Global Policy".to_owned()),
            content: Some("Always keep concise summaries.".to_owned()),
            inject_mode: PinnedContextInjectMode::EveryTurn,
            priority: 10,
            actor: PinnedContextActor::User,
            locked: true,
            tags: vec!["core".to_owned()],
            ..Default::default()
        })
        .unwrap();
    let snapshot = store.snapshot(Some("thread-1"), false).unwrap();

    assert_eq!(snapshot.schema_version, PINNED_CONTEXT_SCHEMA_VERSION_V1);
    assert_eq!(event.schema_version, PINNED_CONTEXT_EVENT_SCHEMA_VERSION_V1);
    assert_eq!(event.event, PinnedContextEventKind::Pinned);

    let entry_json = serde_json::to_value(&entry).unwrap();
    assert_required_keys_present(
        &defs["PinnedContextEntry"],
        &entry_json,
        "PinnedContextEntry",
    );
    assert_properties_cover_serialized_keys(
        &defs["PinnedContextEntry"],
        &entry_json,
        "PinnedContextEntry",
    );

    let snap_json = serde_json::to_value(&snapshot).unwrap();
    assert_required_keys_present(
        &defs["PinnedContextSnapshot"],
        &snap_json,
        "PinnedContextSnapshot",
    );
    assert_properties_cover_serialized_keys(
        &defs["PinnedContextSnapshot"],
        &snap_json,
        "PinnedContextSnapshot",
    );

    let ui_json = serde_json::to_value(&snapshot.ui_component).unwrap();
    assert_required_keys_present(
        &defs["PinnedContextUiPayload"],
        &ui_json,
        "PinnedContextUiPayload",
    );
    assert_properties_cover_serialized_keys(
        &defs["PinnedContextUiPayload"],
        &ui_json,
        "PinnedContextUiPayload",
    );

    let ev_json = serde_json::to_value(&event).unwrap();
    assert_required_keys_present(&defs["PinnedContextEvent"], &ev_json, "PinnedContextEvent");
    assert_properties_cover_serialized_keys(
        &defs["PinnedContextEvent"],
        &ev_json,
        "PinnedContextEvent",
    );
}
