use std::fs;
use std::path::PathBuf;

use agent_compaction::adapters::AnthropicAdapter;
use agent_compaction::engine::{CompactionEngine, CompactionRequest};
use agent_compaction::hooks::{
    CompactionOutcome, CompactionTrigger, DiscoveredHooks, HOOK_SCHEMA_VERSION_V1, HookDefinition,
    HookEvent, HookRunner, HookSource, ProviderKind, SkillRef,
};
use agent_compaction::pre_compact::{PreCompactOptions, PreCompactOutputFormat, run_pre_compact};
use agent_compaction::profiles::CompactionProfile;
use agent_compaction::reload::{
    ReloadOutputFormat, SessionState, StateStore, build_reload_output_with_live_state,
    render_reload_output,
};
use agent_compaction::state_blocks::{LiveStateEntry, StateKeySource};
use serde_json::{Value, json};
use tempfile::TempDir;

fn make_request(
    profile: Option<CompactionProfile>,
    target_tokens: u64,
    active_skills: Vec<SkillRef>,
    messages: Vec<Value>,
) -> CompactionRequest {
    CompactionRequest {
        compaction_id: None,
        session_id: "state-blocks-test".to_owned(),
        thread_id: Some("thr-state".to_owned()),
        parent_thread_id: None,
        run_id: None,
        project: Some("demo".to_owned()),
        provider: ProviderKind::Claude,
        model: "claude-sonnet-4".to_owned(),
        trigger: CompactionTrigger::Auto,
        tokens_before: None,
        target_tokens,
        cwd: None,
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills,
        rehydrate_budget_tokens: None,
        profile,
        pinned_context: Vec::new(),
        messages,
    }
}

#[test]
fn inbox_supersedes_status_updates_and_widgets_keeping_latest_and_protected() {
    let tmp = TempDir::new().unwrap();
    let hook_path = tmp.path().join("protect-idx.sh");
    // Hook protects original index 2 (an earlier status update that would otherwise be superseded).
    let script = format!(
        r#"#!/bin/sh
cat >/dev/null
printf '{{"schema_version":{HOOK_SCHEMA_VERSION_V1},"decision":"allow","protect_indices":[2]}}\n'
"#
    );
    fs::write(&hook_path, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&hook_path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&hook_path, perms).unwrap();
    }

    let hook = HookDefinition {
        name: "protect-status-2".to_owned(),
        event: HookEvent::PreCompact,
        command: hook_path,
        args: Vec::new(),
        timeout_ms: 2_000,
        source: HookSource::EnvConfig,
    };
    let runner = HookRunner::new(DiscoveredHooks {
        pre_compact: vec![hook],
        pre_evict: Vec::new(),
        post_compact: Vec::new(),
        warnings: Vec::new(),
    });
    let engine = CompactionEngine::with_salience_defaults(runner, Box::new(AnthropicAdapter));
    let profile = CompactionProfile::builtin("inbox").unwrap();
    assert!(profile.supersede_keyed_state);
    assert!(profile.protect_latest_state_blocks);

    let mut messages = Vec::new();
    // 10 consecutive project status updates with explicit metadata key.
    for rev in 1..=10 {
        messages.push(json!({
            "role": "assistant",
            "metadata": { "state_key": "project:demo:status" },
            "content": [{"type": "text", "text": format!("demo-status-rev-{rev}: progress {}%", rev * 10)}]
        }));
    }
    // 3 revisions of a t3.widget.v1 snapshot.
    for rev in 1..=3 {
        messages.push(json!({
            "role": "assistant",
            "content": [{"type": "text", "text": format!("```t3.widget.v1\n{{\"widget_id\":\"summary\",\"rev\":{rev}}}\n```")}]
        }));
    }
    // 2 revisions of an OpenUI snapshot.
    for rev in 1..=2 {
        messages.push(json!({
            "role": "assistant",
            "content": [{"type": "text", "text": format!("```openui\n{{\"surfaceId\":\"board\",\"rev\":{rev}}}\n```")}]
        }));
    }
    // Protected active-skill message.
    let skill_path = tmp.path().join("SKILL.md");
    fs::write(&skill_path, "# Demo Skill\nAlways preserve this.").unwrap();
    messages.push(json!({
        "role": "user",
        "content": [{"type": "text", "text": format!("Loaded skill from {}", skill_path.display())}]
    }));
    // Recent tail.
    messages.push(json!({
        "role": "user",
        "content": [{"type": "text", "text": "Keep watching status."}]
    }));

    let active_skills = vec![SkillRef::new(
        "demo-skill",
        skill_path.display().to_string(),
    )];
    let result = engine.compact(make_request(Some(profile), 400, active_skills, messages));
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    let serialized = Value::Array(result.messages.clone()).to_string();

    // Latest status revision survives; unprotected older revisions are gone.
    assert!(serialized.contains("demo-status-rev-10: progress 100%"));
    assert!(
        serialized.contains("demo-status-rev-3: progress 30%"),
        "hook-protected index 2 must survive superseding and salience compaction"
    );
    for rev in [1, 2, 4, 5, 6, 7, 8, 9] {
        assert!(
            !serialized.contains(&format!("demo-status-rev-{rev}:")),
            "status revision {rev} should have been superseded"
        );
    }

    // Only latest t3.widget.v1 and OpenUI snapshots survive.
    assert!(serialized.contains(r#"\"rev\":3"#) || serialized.contains(r#""rev":3"#));
    assert!(!serialized.contains(r#"\"rev\":1"#));
    assert!(serialized.contains(r#"\"surfaceId\":\"board\",\"rev\":2"#));
    assert!(!serialized.contains(r#"\"surfaceId\":\"board\",\"rev\":1"#));

    // Protected skill span survives.
    assert!(serialized.contains(&skill_path.display().to_string()));

    // Superseded records report every dropped revision with superseded_by_index.
    let status_superseded: Vec<_> = result
        .superseded
        .iter()
        .filter(|r| r.state_key == "project:demo:status")
        .collect();
    // 10 total - 1 latest (idx 9) - 1 hook-protected (idx 2) = 8 superseded.
    assert_eq!(status_superseded.len(), 8);
    assert!(status_superseded.iter().all(|r| r.superseded_by_index == 9));

    let t3_superseded: Vec<_> = result
        .superseded
        .iter()
        .filter(|r| r.state_key == "widget:t3.widget.v1:summary")
        .collect();
    assert_eq!(t3_superseded.len(), 2);
    assert!(t3_superseded.iter().all(|r| r.superseded_by_index == 12));

    let openui_superseded: Vec<_> = result
        .superseded
        .iter()
        .filter(|r| r.state_key == "widget:openui:board")
        .collect();
    assert_eq!(openui_superseded.len(), 1);
    assert_eq!(openui_superseded[0].superseded_by_index, 14);

    // Live entries contain the 3 latest unique keys.
    assert_eq!(result.live_state.len(), 3);
    assert!(
        result
            .live_state
            .iter()
            .any(|e| e.state_key == "project:demo:status"
                && e.content.contains("demo-status-rev-10"))
    );
}

#[test]
fn state_store_persists_live_state_overwrites_keys_loads_legacy_and_rehydrates_reload() {
    let tmp = TempDir::new().unwrap();
    let store = StateStore::new(tmp.path().join("state"));

    // Backward-compatible loading of legacy SessionState JSON without `live_state`.
    let legacy_path = store.session_file_path("legacy-sess");
    fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
    fs::write(
        &legacy_path,
        r#"{
  "session_id": "legacy-sess",
  "pinned_skills": [],
  "updated_at": "2026-01-01T00:00:00.000Z"
}"#,
    )
    .unwrap();
    let legacy: SessionState = store.load_session("legacy-sess").unwrap();
    assert_eq!(legacy.session_id, "legacy-sess");
    assert!(legacy.live_state.is_empty());

    // Upsert initial live-state entry and overwrite in place.
    store
        .upsert_live_state(
            "sess-1",
            &[LiveStateEntry {
                state_key: "project:demo:status".to_owned(),
                source: StateKeySource::ExplicitMetadata,
                role: "assistant".to_owned(),
                content: "phase 1 (25%)".to_owned(),
                updated_at: "2026-01-01T00:00:01.000Z".to_owned(),
            }],
        )
        .unwrap();
    store
        .upsert_live_state(
            "sess-1",
            &[LiveStateEntry {
                state_key: "project:demo:status".to_owned(),
                source: StateKeySource::ExplicitMetadata,
                role: "assistant".to_owned(),
                content: "phase 2 (75%)".to_owned(),
                updated_at: "2026-01-01T00:00:02.000Z".to_owned(),
            }],
        )
        .unwrap();

    let loaded = store.load_session("sess-1").unwrap();
    assert_eq!(loaded.live_state.len(), 1);
    assert_eq!(
        loaded.live_state["project:demo:status"].content,
        "phase 2 (75%)"
    );

    // Reload output renders `## Live State` with the latest entry.
    let output = build_reload_output_with_live_state(&[], None, Some(&loaded.live_state), None);
    let rendered = render_reload_output(&output, ReloadOutputFormat::Text).unwrap();
    assert!(rendered.contains("## Live State"));
    assert!(rendered.contains("project:demo:status"));
    assert!(rendered.contains("phase 2 (75%)"));
    assert!(!rendered.contains("phase 1 (25%)"));
}

#[test]
fn pre_compact_persists_live_state_when_state_store_configured() {
    let tmp = TempDir::new().unwrap();
    let state_dir: PathBuf = tmp.path().join("state");
    let transcript = tmp.path().join("session.json");
    let payload = json!({
        "messages": [
            {
                "role": "assistant",
                "metadata": { "state_key": "deploy:staging" },
                "content": "staging rev 1"
            },
            {
                "role": "assistant",
                "metadata": { "state_key": "deploy:staging" },
                "content": "staging rev 2 (healthy)"
            }
        ]
    });
    fs::write(&transcript, serde_json::to_string(&payload).unwrap()).unwrap();

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript),
        session_id: Some("precompact-live-state".to_owned()),
        state_dir: Some(state_dir.clone()),
        ..Default::default()
    };

    let discovery_cfg = agent_compaction::hooks::HookDiscoveryConfig::default();
    let _out = run_pre_compact(opts, &discovery_cfg, None).unwrap();

    let store = StateStore::new(state_dir);
    let loaded = store.load_session("precompact-live-state").unwrap();
    assert_eq!(loaded.live_state.len(), 1);
    assert_eq!(
        loaded.live_state["deploy:staging"].content,
        "staging rev 2 (healthy)"
    );
}
