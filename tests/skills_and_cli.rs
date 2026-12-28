use std::fs;

use clap::Parser;
use serde_json::{Value, json};
use tempfile::TempDir;

use agent_compaction::cli::{self, Cli};
use agent_compaction::hooks::SkillRef;
use agent_compaction::proxy::{ENV_AGENT_COMPACTION_PROXY_MODE, ProxyMode};
use agent_compaction::skills::{
    SkillPinStore, build_skill_pinned_context, find_protected_skill_indices,
    format_skill_reload_blocks,
};

#[test]
fn skill_store_roundtrip_and_helpers() {
    let dir = TempDir::new().expect("tempdir");
    let store_path = dir.path().join("skills.json");

    let mut store = SkillPinStore::new();
    store.pin(SkillRef::new("alpha", "/skills/alpha/SKILL.md"));
    store.pin(SkillRef::new("beta", "/skills/beta/SKILL.md"));
    // Re-pinning alpha updates its path without duplicating.
    store.pin(SkillRef::new("alpha", "/skills/alpha-v2/SKILL.md"));
    assert_eq!(store.list().len(), 2);
    assert_eq!(store.list()[0].path, "/skills/alpha-v2/SKILL.md");

    store.save(&store_path).expect("save store");
    let loaded = SkillPinStore::load(&store_path).expect("load store");
    assert_eq!(loaded, store);

    let messages = vec![
        json!({"role": "user", "content": "regular message"}),
        json!({"role": "assistant", "content": "loaded /skills/alpha-v2/SKILL.md"}),
        json!({"role": "user", "content": "using beta workflow"}),
    ];
    let protected = find_protected_skill_indices(&messages, loaded.list());
    assert_eq!(protected, vec![1, 2]);

    let pinned = build_skill_pinned_context(loaded.list()).expect("pinned context");
    assert_eq!(pinned.id, "active-skills");
    assert!(pinned.text.contains("alpha"));
    assert!(pinned.text.contains("beta"));

    let blocks_all = format_skill_reload_blocks(loaded.list(), Some(500));
    assert_eq!(blocks_all.len(), 2);

    let blocks_tight = format_skill_reload_blocks(loaded.list(), Some(20));
    assert_eq!(blocks_tight.len(), 1);
    assert_eq!(blocks_tight[0].id, "reload-skill:alpha");
}

#[test]
fn cli_subcommands_execute_cleanly() {
    let dir = TempDir::new().expect("tempdir");
    let transcript = dir.path().join("transcript.json");
    fs::write(
        &transcript,
        serde_json::to_string(&json!([
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"}
        ]))
        .expect("serialize transcript"),
    )
    .expect("write transcript");

    let compact_cli = Cli::parse_from([
        "agent-compaction",
        "--config-dir",
        dir.path().to_str().expect("utf8 path"),
        "compact",
        "--input",
        transcript.to_str().expect("utf8 path"),
        "--provider",
        "claude",
        "--model",
        "sonnet",
        "--trigger",
        "manual",
        "--skill",
        "rust=/skills/rust/SKILL.md",
        "--stats",
    ]);
    let compact_out = cli::run(compact_cli).expect("compact cli");
    let compact_json: Value = serde_json::from_str(&compact_out).expect("compact json");
    assert_eq!(compact_json["outcome"], "applied");
    assert!(compact_json["payload"].is_array());
    assert!(compact_json["stats"]["tokens_after"].is_u64());

    // Default (without --stats) outputs the compacted payload directly.
    let compact_payload_cli = Cli::parse_from([
        "agent-compaction",
        "--config-dir",
        dir.path().to_str().expect("utf8 path"),
        "compact",
        "--input",
        transcript.to_str().expect("utf8 path"),
        "--format",
        "auto",
    ]);
    let payload_out = cli::run(compact_payload_cli).expect("compact payload cli");
    let payload_json: Value = serde_json::from_str(&payload_out).expect("payload json");
    assert!(payload_json.is_array());

    let reload_cli = Cli::parse_from([
        "agent-compaction",
        "reload",
        "--skill",
        "rust=/skills/rust/SKILL.md",
        "--budget-tokens",
        "1000",
    ]);
    let reload_out = cli::run(reload_cli).expect("reload cli");
    let reload_json: Value = serde_json::from_str(&reload_out).expect("reload json");
    assert_eq!(reload_json["rehydrate_blocks"].as_array().unwrap().len(), 1);

    let hooks_list_cli = Cli::parse_from([
        "agent-compaction",
        "--config-dir",
        dir.path().to_str().expect("utf8 path"),
        "hooks",
        "list",
    ]);
    let hooks_list_out = cli::run(hooks_list_cli).expect("hooks list cli");
    let hooks_list_json: Value = serde_json::from_str(&hooks_list_out).expect("hooks list json");
    assert!(hooks_list_json["pre_compact"].is_array());
    assert!(hooks_list_json["post_compact"].is_array());

    let hooks_test_cli = Cli::parse_from([
        "agent-compaction",
        "--config-dir",
        dir.path().to_str().expect("utf8 path"),
        "hooks",
        "test",
        "--event",
        "post-compact",
        "--outcome",
        "applied",
    ]);
    let hooks_test_out = cli::run(hooks_test_cli).expect("hooks test cli");
    let hooks_test_json: Value = serde_json::from_str(&hooks_test_out).expect("hooks test json");
    assert!(hooks_test_json["executions"].is_array());

    let proxy_cli = Cli::try_parse_from([
        "agent-compaction",
        "proxy",
        "--listen",
        "127.0.0.1:0",
        "--upstream",
        "http://127.0.0.1:9999",
        "--provider",
        "gemini",
        "--threshold-tokens",
        "50000",
        "--target-tokens",
        "30000",
        "--inline-wait-ms",
        "2500",
    ])
    .expect("proxy cli parse");
    match proxy_cli.command {
        agent_compaction::cli::Commands::Proxy(args) => {
            assert_eq!(args.upstream.as_deref(), Some("http://127.0.0.1:9999"));
            assert_eq!(args.threshold_tokens, Some(50_000));
            assert_eq!(args.target_tokens, Some(30_000));
            assert_eq!(args.inline_wait_ms, 2_500);
        }
        other => panic!("expected Proxy command, got {other:?}"),
    }
}

#[test]
fn proxy_mode_cli_and_env_parsing() {
    for (raw, expected) in [
        ("proactive", ProxyMode::Proactive),
        ("overflow-only", ProxyMode::OverflowOnly),
        ("passthrough", ProxyMode::Passthrough),
    ] {
        let parsed = Cli::try_parse_from([
            "agent-compaction",
            "proxy",
            "--upstream",
            "http://127.0.0.1:9999",
            "--mode",
            raw,
        ])
        .unwrap_or_else(|e| panic!("failed to parse --mode {raw}: {e}"));
        match parsed.command {
            agent_compaction::cli::Commands::Proxy(args) => {
                assert_eq!(args.mode, Some(expected));
                assert_eq!(cli::resolve_proxy_mode(args.mode).unwrap(), expected);
            }
            other => panic!("expected Proxy command, got {other:?}"),
        }
    }

    assert!(
        Cli::try_parse_from([
            "agent-compaction",
            "proxy",
            "--upstream",
            "http://127.0.0.1:9999",
            "--mode",
            "bogus-mode",
        ])
        .is_err()
    );

    // Env fallback and invalid env rejection.
    unsafe {
        std::env::set_var(ENV_AGENT_COMPACTION_PROXY_MODE, "overflow-only");
    }
    assert_eq!(
        cli::resolve_proxy_mode(None).unwrap(),
        ProxyMode::OverflowOnly
    );
    // Explicit CLI flag overrides env.
    assert_eq!(
        cli::resolve_proxy_mode(Some(ProxyMode::Passthrough)).unwrap(),
        ProxyMode::Passthrough
    );
    unsafe {
        std::env::set_var(ENV_AGENT_COMPACTION_PROXY_MODE, "invalid-env-mode");
    }
    let err = cli::resolve_proxy_mode(None).unwrap_err();
    assert!(err.contains(ENV_AGENT_COMPACTION_PROXY_MODE));
    unsafe {
        std::env::remove_var(ENV_AGENT_COMPACTION_PROXY_MODE);
    }
    assert_eq!(cli::resolve_proxy_mode(None).unwrap(), ProxyMode::Proactive);
}
