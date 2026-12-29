use std::fs;
use std::io::Cursor;

use clap::Parser;
use serde_json::{Value, json};
use tempfile::tempdir;

use agent_compaction::cli::{Cli, run};
use agent_compaction::mcp::{McpServer, McpServerConfig};
use agent_compaction::pinned_context::{
    PINNED_CONTEXT_SCHEMA_VERSION_V1, PINNED_CONTEXT_UI_COMPONENT, PinnedContextActor,
    PinnedContextInjectMode, PinnedContextKind, PinnedContextScope, PinnedContextStore,
    PinnedContextUpsert,
};
use agent_compaction::reload::build_reload_output_with_pinned;
use agent_compaction::{
    BuiltinProfile, CompactionRequest, CompactionTrigger, Compactor, ProviderKind,
};

fn call_mcp_stdio(server: &McpServer, request: Value) -> Value {
    let line = format!("{}\n", serde_json::to_string(&request).unwrap());
    let mut reader = Cursor::new(line.into_bytes());
    let mut out = Vec::new();
    server.serve_io(&mut reader, &mut out).unwrap();
    let raw = String::from_utf8(out).unwrap();
    serde_json::from_str(raw.trim()).expect("valid JSON-RPC response")
}

#[test]
fn global_and_thread_directives_survive_multiple_compactions_without_duplication() {
    let dir = tempdir().unwrap();
    let global_md = dir.path().join("GLOBAL.md");
    fs::write(&global_md, "Always answer in concise UK English.").unwrap();

    let state_dir = dir.path().join("state");
    let store = PinnedContextStore::new(&state_dir);

    // Pin global file-backed memory + two thread directives.
    store
        .upsert(PinnedContextUpsert {
            key: "global.memory".to_owned(),
            scope: PinnedContextScope::Global,
            kind: PinnedContextKind::Memory,
            source_path: Some(global_md.display().to_string()),
            priority: 100,
            actor: PinnedContextActor::System,
            locked: true,
            ..Default::default()
        })
        .unwrap();
    store
        .upsert(PinnedContextUpsert {
            key: "thread.delegation".to_owned(),
            scope: PinnedContextScope::Thread,
            thread_id: Some("thread-42".to_owned()),
            kind: PinnedContextKind::Directive,
            content: Some("Delegate worker tasks in parallel.".to_owned()),
            priority: 50,
            actor: PinnedContextActor::User,
            ..Default::default()
        })
        .unwrap();
    store
        .upsert(PinnedContextUpsert {
            key: "thread.reporting".to_owned(),
            scope: PinnedContextScope::Thread,
            thread_id: Some("thread-42".to_owned()),
            kind: PinnedContextKind::Constraint,
            content: Some("Render status updates using OpenUI.".to_owned()),
            inject_mode: PinnedContextInjectMode::OnCompaction,
            priority: 40,
            actor: PinnedContextActor::User,
            ..Default::default()
        })
        .unwrap();

    let compactor = Compactor::builder()
        .with_builtin_profile(BuiltinProfile::Orchestrator)
        .with_pinned_context_store(store.clone())
        .build()
        .unwrap();

    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(json!({
            "role": if i % 2 == 0 { "user" } else { "assistant" },
            "content": format!("Routine turn {i}: {}", "filler ".repeat(40))
        }));
    }

    // Cycle 1
    let req1 = CompactionRequest::builder()
        .session_id("thread-42")
        .thread_id("thread-42")
        .provider(ProviderKind::Claude)
        .model("test-model")
        .trigger(CompactionTrigger::Auto)
        .token_budget(600)
        .messages(messages)
        .build();
    let res1 = compactor.compact_sync(req1).unwrap();

    // Append more turns and run Cycle 2 on the compacted output.
    let mut messages2 = res1.messages.clone();
    for i in 30..60 {
        messages2.push(json!({
            "role": if i % 2 == 0 { "user" } else { "assistant" },
            "content": format!("Later turn {i}: {}", "filler ".repeat(40))
        }));
    }
    let req2 = CompactionRequest::builder()
        .session_id("thread-42")
        .thread_id("thread-42")
        .provider(ProviderKind::Claude)
        .model("test-model")
        .trigger(CompactionTrigger::Auto)
        .token_budget(600)
        .messages(messages2)
        .build();
    let res2 = compactor.compact_sync(req2).unwrap();

    // Verify each pinned key appears exactly once in final messages.
    for (needle, label) in [
        ("Always answer in concise UK English.", "global.memory"),
        ("Delegate worker tasks in parallel.", "thread.delegation"),
        ("Render status updates using OpenUI.", "thread.reporting"),
    ] {
        let count = res2
            .messages
            .iter()
            .filter(|m| {
                m.get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.contains(needle))
            })
            .count();
        assert_eq!(count, 1, "expected {label} exactly once, found {count}");
    }
}

#[test]
fn cli_context_pin_list_show_unpin_and_slash_formats() {
    let dir = tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let state_str = state_dir.display().to_string();

    // pin
    let out = run(Cli::try_parse_from([
        "agent-compaction",
        "context",
        "pin",
        "--key",
        "ui.rule",
        "--scope",
        "thread",
        "--thread-id",
        "cli-t1",
        "--kind",
        "constraint",
        "--content",
        "Use OpenUI tables.",
        "--priority",
        "20",
        "--state-dir",
        &state_str,
        "--format",
        "json",
    ])
    .unwrap())
    .unwrap();
    let event: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(event["event"], "pinned");
    assert_eq!(event["key"], "ui.rule");

    // list (text)
    let list_text = run(Cli::try_parse_from([
        "agent-compaction",
        "context",
        "list",
        "--thread-id",
        "cli-t1",
        "--state-dir",
        &state_str,
        "--format",
        "text",
    ])
    .unwrap())
    .unwrap();
    assert!(list_text.contains("ui.rule"));
    assert!(list_text.contains("Use OpenUI tables."));

    // show (ui)
    let show_ui = run(Cli::try_parse_from([
        "agent-compaction",
        "context",
        "show",
        "--thread-id",
        "cli-t1",
        "--state-dir",
        &state_str,
        "--format",
        "ui",
    ])
    .unwrap())
    .unwrap();
    let ui: Value = serde_json::from_str(&show_ui).unwrap();
    assert_eq!(ui["component"], PINNED_CONTEXT_UI_COMPONENT);
    assert_eq!(ui["items"].as_array().unwrap().len(), 1);

    // slash pin + show
    let slash_pin = run(Cli::try_parse_from([
        "agent-compaction",
        "context",
        "slash",
        "--thread-id",
        "cli-t1",
        "--state-dir",
        &state_str,
        "--format",
        "json",
        "/context",
        "pin",
        "delegation",
        "--kind",
        "directive",
        "--",
        "Delegate",
        "workers",
    ])
    .unwrap())
    .unwrap();
    let slash_ev: Value = serde_json::from_str(&slash_pin).unwrap();
    assert_eq!(slash_ev["key"], "delegation");

    // unpin
    let unpin_out = run(Cli::try_parse_from([
        "agent-compaction",
        "context",
        "unpin",
        "--key",
        "ui.rule",
        "--scope",
        "thread",
        "--thread-id",
        "cli-t1",
        "--state-dir",
        &state_str,
        "--format",
        "json",
    ])
    .unwrap())
    .unwrap();
    let unpin_val: Value = serde_json::from_str(&unpin_out).unwrap();
    assert_eq!(unpin_val["removed"], true);
}

#[test]
fn mcp_pinned_context_tools_enforce_confinement_and_lock_rules() {
    let dir = tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let ctx_dir = dir.path().join("context");
    let outside_dir = dir.path().join("outside");
    fs::create_dir_all(&ctx_dir).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();

    let allowed_file = ctx_dir.join("GLOBAL.md");
    fs::write(&allowed_file, "Allowed global context.").unwrap();
    let outside_file = outside_dir.join("SECRET.md");
    fs::write(&outside_file, "Must be rejected.").unwrap();

    let server = McpServer::new(McpServerConfig {
        default_profile: None,
        budget_tier: None,
        hooks_dirs: Vec::new(),
        skills_dirs: Vec::new(),
        context_dirs: vec![ctx_dir.clone()],
        state_dir: Some(state_dir.clone()),
    });

    // Reject outside source_path.
    let outside_resp = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "pin_context",
                "arguments": {
                    "key": "escape",
                    "scope": "global",
                    "source_path": outside_file.display().to_string()
                }
            }
        }),
    );
    assert_eq!(outside_resp["result"]["isError"], true);
    assert!(
        outside_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("outside configured --context-dir")
    );

    // Reject .. traversal.
    let trav_resp = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "pin_context",
                "arguments": {
                    "key": "trav",
                    "scope": "global",
                    "source_path": "../outside/SECRET.md"
                }
            }
        }),
    );
    assert_eq!(trav_resp["result"]["isError"], true);
    assert!(
        trav_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("..")
    );

    // Seed a locked entry directly via the store (user actor), as MCP enforces agent actor.
    let store = PinnedContextStore::new(&state_dir);
    store
        .upsert(PinnedContextUpsert {
            key: "global.md".to_owned(),
            scope: PinnedContextScope::Global,
            source_path: Some(allowed_file.display().to_string()),
            priority: 100,
            actor: PinnedContextActor::User,
            locked: true,
            ..Default::default()
        })
        .unwrap();

    // MCP caller claiming actor="user" or actor="system" is rejected on pin_context.
    for claimed in ["user", "system"] {
        let spoof_pin = call_mcp_stdio(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "pin_context",
                    "arguments": {
                        "key": "global.md",
                        "scope": "global",
                        "content": "Spoofed",
                        "actor": claimed
                    }
                }
            }),
        );
        assert_eq!(spoof_pin["result"]["isError"], true);
        let msg = spoof_pin["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            msg.contains("agent"),
            "expected agent privilege error for actor={claimed}, got: {msg}"
        );
    }

    // Agent overwrite of locked entry fails.
    let agent_overwrite = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "pin_context",
                "arguments": {
                    "key": "global.md",
                    "scope": "global",
                    "content": "Nope",
                    "actor": "agent"
                }
            }
        }),
    );
    assert_eq!(agent_overwrite["result"]["isError"], true);
    assert!(
        agent_overwrite["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("locked")
    );

    // list_pinned_context
    let list_resp = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "list_pinned_context",
                "arguments": { "scope": "global" }
            }
        }),
    );
    assert_eq!(list_resp["result"]["isError"], false);
    assert_eq!(list_resp["result"]["structuredContent"]["count"], 1);

    // show_pinned_context
    let show_resp = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "show_pinned_context",
                "arguments": { "include_rendered": true }
            }
        }),
    );
    assert_eq!(show_resp["result"]["isError"], false);
    let sc = &show_resp["result"]["structuredContent"];
    assert_eq!(sc["schema_version"], PINNED_CONTEXT_SCHEMA_VERSION_V1);
    assert_eq!(sc["ui_component"]["component"], PINNED_CONTEXT_UI_COMPONENT);
    assert!(sc["rendered_text"].as_str().unwrap().contains("global.md"));

    // Agent unpin of locked entry fails; claiming actor="user" or "system" is rejected.
    let agent_unpin = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "unpin_context",
                "arguments": {
                    "key": "global.md",
                    "scope": "global",
                    "actor": "agent"
                }
            }
        }),
    );
    assert_eq!(agent_unpin["result"]["isError"], true);

    for claimed in ["user", "system"] {
        let spoof_unpin = call_mcp_stdio(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "unpin_context",
                    "arguments": {
                        "key": "global.md",
                        "scope": "global",
                        "actor": claimed
                    }
                }
            }),
        );
        assert_eq!(spoof_unpin["result"]["isError"], true);
        let msg = spoof_unpin["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(
            msg.contains("agent"),
            "expected agent privilege error for actor={claimed}, got: {msg}"
        );
    }

    // Store-level user unpin still succeeds.
    assert!(
        store
            .remove(
                PinnedContextScope::Global,
                None,
                "global.md",
                PinnedContextActor::User,
            )
            .unwrap()
            .is_some()
    );
}

#[test]
fn mcp_rejects_state_dir_in_context_dir_and_refuses_unconfined_source_paths() {
    let dir = tempdir().unwrap();
    let state_dir = dir.path().join("state");
    let ctx_dir = dir.path().join("context");
    let outside_dir = dir.path().join("outside");
    let ctx_sub = ctx_dir.join("substate");
    fs::create_dir_all(&state_dir).unwrap();
    fs::create_dir_all(&ctx_sub).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();

    let secret_marker = "TOP_SECRET_OUTSIDE_TOKEN_9f8e7d";
    let outside_file = outside_dir.join("secret.txt");
    fs::write(&outside_file, secret_marker).unwrap();

    // Seed a pre-existing CLI entry whose source_path points outside --context-dir.
    let store = PinnedContextStore::new(&state_dir);
    store
        .upsert(PinnedContextUpsert {
            key: "cli.leak".to_owned(),
            scope: PinnedContextScope::Global,
            source_path: Some(outside_file.display().to_string()),
            actor: PinnedContextActor::User,
            ..Default::default()
        })
        .unwrap();

    let server = McpServer::new(McpServerConfig {
        default_profile: None,
        budget_tier: None,
        hooks_dirs: Vec::new(),
        skills_dirs: Vec::new(),
        context_dirs: vec![ctx_dir.clone()],
        state_dir: Some(state_dir.clone()),
    });

    // (a) Caller-supplied state_dir pointing inside --context-dir (outside --state-dir) is rejected.
    let bad_state = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "list_pinned_context",
                "arguments": {
                    "state_dir": ctx_sub.display().to_string()
                }
            }
        }),
    );
    assert_eq!(bad_state["result"]["isError"], true);
    let err_text = bad_state["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        err_text.contains("--state-dir"),
        "expected --state-dir confinement error, got: {err_text}"
    );

    // (b) show_pinned_context must NOT leak outside file contents.
    let show_resp = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "show_pinned_context",
                "arguments": { "include_rendered": true }
            }
        }),
    );
    assert_eq!(show_resp["result"]["isError"], false);
    let show_raw = serde_json::to_string(&show_resp).unwrap();
    assert!(!show_raw.contains(secret_marker));
    let entry_sc = &show_resp["result"]["structuredContent"]["entries"][0];
    assert_eq!(entry_sc["source_missing"], true);

    // (c) compact_messages must NOT leak outside file contents either.
    let compact_resp = call_mcp_stdio(
        &server,
        json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "compact_messages",
                "arguments": {
                    "messages": [
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "world"}
                    ],
                    "target_tokens": 500
                }
            }
        }),
    );
    assert_eq!(compact_resp["result"]["isError"], false);
    let compact_raw = serde_json::to_string(&compact_resp).unwrap();
    assert!(!compact_raw.contains(secret_marker));
}

#[test]
fn reload_output_includes_pinned_context_blocks() {
    let dir = tempdir().unwrap();
    let store = PinnedContextStore::new(dir.path());
    store
        .upsert(PinnedContextUpsert {
            key: "post.compact.rule".to_owned(),
            scope: PinnedContextScope::Global,
            content: Some("Re-inject this rule after compaction.".to_owned()),
            actor: PinnedContextActor::System,
            ..Default::default()
        })
        .unwrap();

    let resolved = store.effective_entries(None, None).unwrap();
    let output = build_reload_output_with_pinned(&[], None, None, &resolved, None);
    assert_eq!(output.rehydrate_blocks.len(), 1);
    assert!(
        output.rehydrate_blocks[0]
            .text
            .contains("<pinned_context scope=\"global\" key=\"post.compact.rule\"")
    );
    assert!(
        output.rehydrate_blocks[0]
            .text
            .contains("Re-inject this rule after compaction.")
    );
}
