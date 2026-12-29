use std::fs;
use std::path::Path;

use serde_json::{Map, Value, json};
use tempfile::TempDir;

use agent_compaction::engine::{
    CompactionEngine, CompactionError, CompactionPlan, CompactionRequest, CompactionStrategy,
    DeterministicOverflowFallback, GenericWireAdapter, OverflowFallback, StrategyOutput,
    TailKeepStrategy,
};
use agent_compaction::hooks::{
    CompactionOutcome, CompactionTrigger, HOOK_SCHEMA_VERSION_V1, HookDecision,
    HookDiscoveryConfig, HookEvent, HookRunner, HookStatus, PinnedContext, PostCompactInput,
    PostCompactOutput, PreCompactInput, PreCompactOutput, ProviderKind, RehydrateBlock, SkillRef,
    discover_hooks, truncate_utf8_bytes,
};

fn write_executable_script(path: &Path, body: &str) {
    use std::io::Write;

    let parent = path.parent().expect("hook parent dir");
    fs::create_dir_all(parent).expect("create hook parent dir");
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("hook.sh");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", std::process::id()));
    {
        let mut file = fs::File::create(&tmp_path).expect("create temp hook script");
        file.write_all(body.as_bytes()).expect("write hook script");
        file.sync_all().expect("sync hook script");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&tmp_path).expect("stat script").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&tmp_path, perms).expect("chmod +x");
    }
    fs::rename(&tmp_path, path).expect("atomically rename hook script");
}

fn sample_request(trigger: CompactionTrigger) -> CompactionRequest {
    CompactionRequest {
        compaction_id: Some("cmp_01test0000000000".to_owned()),
        session_id: "sess-1".to_owned(),
        thread_id: Some("thr-1".to_owned()),
        parent_thread_id: None,
        run_id: Some("run-1".to_owned()),
        project: Some("ergondev/agent-compaction".to_owned()),
        provider: ProviderKind::Claude,
        model: "claude-sonnet".to_owned(),
        trigger,
        tokens_before: Some(215_000),
        target_tokens: 120_000,
        cwd: Some("/workspace/project".to_owned()),
        transcript_path: Some("/workspace/transcript.jsonl".to_owned()),
        issue_ids: vec!["issue-1".to_owned()],
        active_skills: vec![SkillRef::new("rust-dev", "/skills/rust-dev/SKILL.md")],
        rehydrate_budget_tokens: Some(4_000),
        profile: None,
        pinned_context: Vec::new(),
        messages: vec![
            json!({"role": "user", "content": "first message"}),
            json!({"role": "assistant", "content": "second message", "tool_use_id": "toolu_123"}),
            json!({"role": "user", "content": "latest message"}),
        ],
    }
}

struct FailingStrategy;

impl CompactionStrategy for FailingStrategy {
    fn compact(&self, _plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
        Err(CompactionError::StrategyFailed(
            "simulated strategy failure".to_owned(),
        ))
    }
}

struct FailingFallback;

impl OverflowFallback for FailingFallback {
    fn fallback(&self, _plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
        Err(CompactionError::FallbackFailed(
            "simulated fallback failure".to_owned(),
        ))
    }
}

#[test]
fn schema_roundtrip_all_v1_payloads() {
    let pre_in = PreCompactInput {
        schema_version: HOOK_SCHEMA_VERSION_V1,
        event: HookEvent::PreCompact,
        compaction_id: "cmp_01abc".to_owned(),
        session_id: "sess_1".to_owned(),
        thread_id: Some("thr_1".to_owned()),
        parent_thread_id: Some("thr_0".to_owned()),
        run_id: Some("run_1".to_owned()),
        project: Some("owner/repo".to_owned()),
        provider: ProviderKind::Gemini,
        model: "gemini-pro".to_owned(),
        trigger: CompactionTrigger::Periodic,
        tokens_before: 215_000,
        target_tokens: 120_000,
        cwd: Some("/work".to_owned()),
        transcript_path: Some("/work/t.jsonl".to_owned()),
        issue_ids: vec!["id-1".to_owned()],
        active_skills: vec![SkillRef::new("skill-name", "/path/to/SKILL.md")],
        messages: vec![json!({"role": "user", "text": "hello"})],
    };

    let pre_in_json = serde_json::to_value(&pre_in).expect("serialize PreCompactInput");
    assert_eq!(pre_in_json["schema_version"], 1);
    assert_eq!(pre_in_json["event"], "pre_compact");
    assert_eq!(pre_in_json["provider"], "gemini");
    assert_eq!(pre_in_json["trigger"], "periodic");
    let pre_in_back: PreCompactInput =
        serde_json::from_value(pre_in_json).expect("deserialize PreCompactInput");
    assert_eq!(pre_in, pre_in_back);

    let mut meta = Map::new();
    meta.insert("checkpoint_id".to_owned(), json!("chk_42"));
    let pre_out = PreCompactOutput {
        decision: Some(HookDecision::Defer),
        reason: Some("mid-tool-batch".to_owned()),
        protect_indices: vec![0, 3, 4],
        protect_tool_use_ids: vec!["toolu_123".to_owned()],
        pinned_context: vec![PinnedContext {
            id: "checkpoint".to_owned(),
            text: "keep this".to_owned(),
        }],
        extra_instructions: vec!["Preserve deployment checklist.".to_owned()],
        pinned_skills: vec![SkillRef::new("release", "/skills/release/SKILL.md")],
        metadata: Some(meta.clone()),
    };
    let pre_out_json = serde_json::to_value(&pre_out).expect("serialize PreCompactOutput");
    assert_eq!(pre_out_json["decision"], "defer");
    let pre_out_back: PreCompactOutput =
        serde_json::from_value(pre_out_json).expect("deserialize PreCompactOutput");
    assert_eq!(pre_out, pre_out_back);

    // Empty JSON object must deserialize to default PreCompactOutput (all fields optional).
    let empty_pre_out: PreCompactOutput =
        serde_json::from_str("{}").expect("empty PreCompactOutput");
    assert_eq!(empty_pre_out, PreCompactOutput::default());

    let post_in = PostCompactInput {
        schema_version: HOOK_SCHEMA_VERSION_V1,
        event: HookEvent::PostCompact,
        compaction_id: "cmp_01abc".to_owned(),
        session_id: "sess_1".to_owned(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: Some("owner/repo".to_owned()),
        provider: ProviderKind::Codex,
        model: "gpt-codex".to_owned(),
        trigger: CompactionTrigger::Overflow,
        outcome: CompactionOutcome::Fallback,
        reason: Some("primary failed".to_owned()),
        tokens_before: 215_000,
        tokens_after: 108_000,
        duration_ms: 840,
        cwd: None,
        transcript_path: None,
        compacted_summary: Some("summary".to_owned()),
        rehydrate_budget_tokens: Some(4_000),
        active_skills: vec![SkillRef::new("skill-name", "/path/to/SKILL.md")],
        evicted_items: Vec::new(),
        metadata: meta,
    };
    let post_in_json = serde_json::to_value(&post_in).expect("serialize PostCompactInput");
    assert_eq!(post_in_json["schema_version"], 1);
    assert_eq!(post_in_json["event"], "post_compact");
    assert_eq!(post_in_json["outcome"], "fallback");
    assert_eq!(post_in_json["metadata"]["checkpoint_id"], "chk_42");
    let post_in_back: PostCompactInput =
        serde_json::from_value(post_in_json).expect("deserialize PostCompactInput");
    assert_eq!(post_in, post_in_back);

    let post_out = PostCompactOutput {
        rehydrate_blocks: vec![RehydrateBlock {
            id: "live-state".to_owned(),
            role: "user".to_owned(),
            text: "restored state".to_owned(),
        }],
        reload_skills: vec![SkillRef::new("skill-name", "/path/to/SKILL.md")],
    };
    let post_out_json = serde_json::to_value(&post_out).expect("serialize PostCompactOutput");
    let post_out_back: PostCompactOutput =
        serde_json::from_value(post_out_json).expect("deserialize PostCompactOutput");
    assert_eq!(post_out, post_out_back);

    let empty_post_out: PostCompactOutput =
        serde_json::from_str("{}").expect("empty PostCompactOutput");
    assert_eq!(empty_post_out, PostCompactOutput::default());
}

#[test]
fn lexicographical_ordering_across_env_and_dropin_hooks() {
    let dir = TempDir::new().expect("tempdir");
    let order_log = dir.path().join("order.log");
    let pre_dir = dir.path().join("hooks.d/pre-compact");

    // Drop-in hooks created out of alphabetical order.
    write_executable_script(
        &pre_dir.join("30-third.sh"),
        &format!(
            "#!/bin/sh\necho 30-third.sh >> '{}'\necho '{{}}'\n",
            order_log.display()
        ),
    );
    write_executable_script(
        &pre_dir.join("10-first.sh"),
        &format!(
            "#!/bin/sh\necho 10-first.sh >> '{}'\necho '{{}}'\n",
            order_log.display()
        ),
    );

    // Env-configured hook named "20-second" should execute between 10-first and 30-third.
    let env_script = dir.path().join("env-second.sh");
    write_executable_script(
        &env_script,
        &format!(
            "#!/bin/sh\necho 20-second >> '{}'\necho '{{}}'\n",
            order_log.display()
        ),
    );
    let env_json = json!({
        "hooks": [{
            "name": "20-second",
            "event": "pre_compact",
            "command": env_script,
            "timeout_ms": 2000
        }]
    })
    .to_string();

    let cfg = HookDiscoveryConfig::default()
        .with_config_dir(dir.path())
        .with_hooks_env(env_json);

    let discovered = discover_hooks(&cfg);
    let names: Vec<&str> = discovered
        .pre_compact
        .iter()
        .map(|h| h.name.as_str())
        .collect();
    assert_eq!(names, vec!["10-first.sh", "20-second", "30-third.sh"]);

    let runner = HookRunner::new(discovered);
    let engine = CompactionEngine::with_defaults(runner, ProviderKind::Generic);
    let result = engine.compact(sample_request(CompactionTrigger::Manual));
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    let recorded = fs::read_to_string(&order_log).expect("read order log");
    let lines: Vec<&str> = recorded.lines().collect();
    assert_eq!(lines, vec!["10-first.sh", "20-second", "30-third.sh"]);
}

#[test]
fn fail_open_on_timeout_nonzero_exit_and_invalid_json() {
    let dir = TempDir::new().expect("tempdir");

    let timeout_script = dir.path().join("timeout.sh");
    write_executable_script(&timeout_script, "#!/bin/sh\nsleep 5\necho '{}'\n");

    let nonzero_script = dir.path().join("nonzero.sh");
    write_executable_script(&nonzero_script, "#!/bin/sh\necho 'boom' >&2\nexit 42\n");

    let invalid_json_script = dir.path().join("invalid.sh");
    write_executable_script(&invalid_json_script, "#!/bin/sh\necho 'not-valid-json{'\n");

    let healthy_script = dir.path().join("healthy.sh");
    write_executable_script(
        &healthy_script,
        "#!/bin/sh\necho '{\"protect_indices\":[0]}'\n",
    );

    let env_json = json!([
        {
            "name": "01-timeout",
            "event": "pre_compact",
            "command": timeout_script,
            "timeout_ms": 100
        },
        {
            "name": "02-nonzero",
            "event": "pre_compact",
            "command": nonzero_script,
            "timeout_ms": 1000
        },
        {
            "name": "03-invalid-json",
            "event": "pre_compact",
            "command": invalid_json_script,
            "timeout_ms": 1000
        },
        {
            "name": "04-healthy",
            "event": "pre_compact",
            "command": healthy_script,
            "timeout_ms": 1000
        }
    ])
    .to_string();

    let cfg = HookDiscoveryConfig::default().with_hooks_env(env_json);
    let runner = HookRunner::from_config(&cfg);
    let engine = CompactionEngine::with_defaults(runner, ProviderKind::Claude);
    let result = engine.compact(sample_request(CompactionTrigger::Auto));

    assert_eq!(result.outcome, CompactionOutcome::Applied);
    assert_eq!(result.pre_compact_report.protect_indices, vec![0]);
    assert_eq!(result.pre_compact_report.executions.len(), 4);
    assert_eq!(
        result.pre_compact_report.executions[0].status,
        HookStatus::TimedOut
    );
    assert!(matches!(
        result.pre_compact_report.executions[1].status,
        HookStatus::NonZeroExit { code: Some(42), .. }
    ));
    assert!(matches!(
        result.pre_compact_report.executions[2].status,
        HookStatus::InvalidJson { .. }
    ));
    assert_eq!(
        result.pre_compact_report.executions[3].status,
        HookStatus::Ok
    );
}

#[test]
fn strict_per_hook_metadata_isolation_between_pre_and_post() {
    let dir = TempDir::new().expect("tempdir");
    let pre_dir = dir.path().join("hooks.d/pre-compact");
    let post_dir = dir.path().join("hooks.d/post-compact");

    let out_a = dir.path().join("post-a.json");
    let out_b = dir.path().join("post-b.json");
    let out_c = dir.path().join("post-c.json");

    // PreCompact hooks A and B return distinct private metadata; C has no PreCompact hook.
    write_executable_script(
        &pre_dir.join("10-alpha.sh"),
        "#!/bin/sh\necho '{\"metadata\":{\"secret_a\":\"only-alpha\"}}'\n",
    );
    write_executable_script(
        &pre_dir.join("20-beta.sh"),
        "#!/bin/sh\necho '{\"metadata\":{\"secret_b\":\"only-beta\"}}'\n",
    );

    // PostCompact hooks dump their exact stdin payload so we can assert metadata isolation.
    write_executable_script(
        &post_dir.join("10-alpha.sh"),
        &format!("#!/bin/sh\ncat > '{}'\necho '{{}}'\n", out_a.display()),
    );
    write_executable_script(
        &post_dir.join("20-beta.sh"),
        &format!("#!/bin/sh\ncat > '{}'\necho '{{}}'\n", out_b.display()),
    );
    write_executable_script(
        &post_dir.join("30-gamma.sh"),
        &format!("#!/bin/sh\ncat > '{}'\necho '{{}}'\n", out_c.display()),
    );

    let cfg = HookDiscoveryConfig::default().with_config_dir(dir.path());
    let runner = HookRunner::from_config(&cfg);
    let engine = CompactionEngine::with_defaults(runner, ProviderKind::Claude);
    let result = engine.compact(sample_request(CompactionTrigger::Manual));
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    let post_a: Value =
        serde_json::from_str(&fs::read_to_string(&out_a).expect("read post_a")).expect("json a");
    let post_b: Value =
        serde_json::from_str(&fs::read_to_string(&out_b).expect("read post_b")).expect("json b");
    let post_c: Value =
        serde_json::from_str(&fs::read_to_string(&out_c).expect("read post_c")).expect("json c");

    assert_eq!(post_a["metadata"], json!({"secret_a": "only-alpha"}));
    assert!(post_a["metadata"].get("secret_b").is_none());

    assert_eq!(post_b["metadata"], json!({"secret_b": "only-beta"}));
    assert!(post_b["metadata"].get("secret_a").is_none());

    assert_eq!(post_c["metadata"], json!({}));
}

#[test]
fn defer_skips_non_overflow_and_is_ignored_on_overflow() {
    let dir = TempDir::new().expect("tempdir");
    let pre_dir = dir.path().join("hooks.d/pre-compact");
    write_executable_script(
        &pre_dir.join("10-defer.sh"),
        "#!/bin/sh\necho '{\"decision\":\"defer\",\"reason\":\"busy-tool-loop\"}'\n",
    );

    let cfg = HookDiscoveryConfig::default().with_config_dir(dir.path());
    let runner = HookRunner::from_config(&cfg);
    let engine = CompactionEngine::with_defaults(runner, ProviderKind::Claude);

    for trigger in [
        CompactionTrigger::Periodic,
        CompactionTrigger::Auto,
        CompactionTrigger::Manual,
    ] {
        let res = engine.compact(sample_request(trigger));
        assert_eq!(
            res.outcome,
            CompactionOutcome::Deferred,
            "trigger {trigger} should defer"
        );
        assert!(res.pre_compact_report.deferred);
        assert!(!res.pre_compact_report.defer_ignored_on_overflow);
        assert_eq!(res.tokens_after, res.tokens_before);
    }

    let overflow_res = engine.compact(sample_request(CompactionTrigger::Overflow));
    assert_eq!(overflow_res.outcome, CompactionOutcome::Applied);
    assert!(!overflow_res.pre_compact_report.deferred);
    assert!(overflow_res.pre_compact_report.defer_ignored_on_overflow);
}

#[test]
fn post_compact_fires_for_all_outcomes_and_only_rehydrates_on_applied_or_fallback() {
    let dir = TempDir::new().expect("tempdir");
    let post_log = dir.path().join("post-outcomes.log");
    let post_script = dir.path().join("post.sh");

    write_executable_script(
        &post_script,
        &format!(
            "#!/bin/sh\ncat >> '{}'\necho '' >> '{}'\necho '{{\"rehydrate_blocks\":[{{\"id\":\"b1\",\"role\":\"user\",\"text\":\"rehydrated\"}}],\"reload_skills\":[{{\"name\":\"s1\",\"path\":\"/skills/s1/SKILL.md\"}}]}}'\n",
            post_log.display(),
            post_log.display()
        ),
    );

    // 1. Applied
    let env_applied = json!([{
        "name": "post-audit",
        "event": "post_compact",
        "command": post_script
    }])
    .to_string();
    let engine_applied = CompactionEngine::new(
        HookRunner::from_config(&HookDiscoveryConfig::default().with_hooks_env(&env_applied)),
        Box::new(GenericWireAdapter::new(ProviderKind::Claude)),
        Box::new(TailKeepStrategy),
        Some(Box::new(DeterministicOverflowFallback)),
    );
    let res_applied = engine_applied.compact(sample_request(CompactionTrigger::Auto));
    assert_eq!(res_applied.outcome, CompactionOutcome::Applied);
    assert_eq!(res_applied.post_compact_report.executions.len(), 1);
    assert_eq!(res_applied.rehydrate_blocks.len(), 1);
    assert_eq!(res_applied.reload_skills.len(), 1);

    // 2. Fallback (primary fails, deterministic fallback succeeds)
    let engine_fallback = CompactionEngine::new(
        HookRunner::from_config(&HookDiscoveryConfig::default().with_hooks_env(&env_applied)),
        Box::new(GenericWireAdapter::new(ProviderKind::Claude)),
        Box::new(FailingStrategy),
        Some(Box::new(DeterministicOverflowFallback)),
    );
    let res_fallback = engine_fallback.compact(sample_request(CompactionTrigger::Overflow));
    assert_eq!(res_fallback.outcome, CompactionOutcome::Fallback);
    assert_eq!(res_fallback.post_compact_report.executions.len(), 1);
    assert_eq!(res_fallback.rehydrate_blocks.len(), 1);
    assert_eq!(res_fallback.reload_skills.len(), 1);

    // 3. Deferred (PreCompact defers)
    let defer_script = dir.path().join("defer.sh");
    write_executable_script(
        &defer_script,
        "#!/bin/sh\necho '{\"decision\":\"defer\",\"reason\":\"wait\"}'\n",
    );
    let env_deferred = json!([
        {
            "name": "pre-defer",
            "event": "pre_compact",
            "command": defer_script
        },
        {
            "name": "post-audit",
            "event": "post_compact",
            "command": post_script
        }
    ])
    .to_string();
    let engine_deferred = CompactionEngine::with_defaults(
        HookRunner::from_config(&HookDiscoveryConfig::default().with_hooks_env(&env_deferred)),
        ProviderKind::Claude,
    );
    let res_deferred = engine_deferred.compact(sample_request(CompactionTrigger::Periodic));
    assert_eq!(res_deferred.outcome, CompactionOutcome::Deferred);
    assert_eq!(res_deferred.post_compact_report.executions.len(), 1);
    assert!(res_deferred.rehydrate_blocks.is_empty());
    assert!(res_deferred.reload_skills.is_empty());

    // 4. Error (both primary and fallback fail)
    let engine_error = CompactionEngine::new(
        HookRunner::from_config(&HookDiscoveryConfig::default().with_hooks_env(&env_applied)),
        Box::new(GenericWireAdapter::new(ProviderKind::Claude)),
        Box::new(FailingStrategy),
        Some(Box::new(FailingFallback)),
    );
    let res_error = engine_error.compact(sample_request(CompactionTrigger::Manual));
    assert_eq!(res_error.outcome, CompactionOutcome::Error);
    assert_eq!(res_error.post_compact_report.executions.len(), 1);
    assert!(res_error.rehydrate_blocks.is_empty());
    assert!(res_error.reload_skills.is_empty());

    // Verify PostCompact observed all 4 outcomes in order.
    let logged = fs::read_to_string(&post_log).expect("read post log");
    let outcomes: Vec<String> = logged
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let v: Value = serde_json::from_str(line).expect("parse logged post payload");
            v["outcome"].as_str().expect("outcome string").to_owned()
        })
        .collect();
    assert_eq!(outcomes, vec!["applied", "fallback", "deferred", "error"]);
}

#[test]
fn pre_evict_veto_and_pin_summary_and_post_compact_evicted_items() {
    let dir = TempDir::new().expect("tempdir");
    let pre_evict_in_path = dir.path().join("pre-evict-in.json");
    let post_in_path = dir.path().join("post-compact-in.json");
    let pre_evict_dir = dir.path().join("hooks.d/pre-evict");
    let post_dir = dir.path().join("hooks.d/post-compact");

    // PreEvict records its stdin and vetoes message index 0 while pinning a summary for index 1.
    write_executable_script(
        &pre_evict_dir.join("10-veto.sh"),
        &format!(
            "#!/bin/sh\ncat > '{}'\necho '{{\"veto_indices\":[0],\"pin_summaries\":[{{\"index\":1,\"summary\":\"Pinned note from index 1\"}}],\"categorise\":[{{\"index\":1,\"category\":\"status\",\"tags\":[\"superseded\"]}}]}}'\n",
            pre_evict_in_path.display()
        ),
    );
    write_executable_script(
        &post_dir.join("10-audit.sh"),
        &format!(
            "#!/bin/sh\ncat > '{}'\necho '{{}}'\n",
            post_in_path.display()
        ),
    );

    let cfg = HookDiscoveryConfig::default().with_config_dir(dir.path());
    let runner = HookRunner::from_config(&cfg);
    let engine = CompactionEngine::with_defaults(runner, ProviderKind::Claude);

    // Build a request where:
    // - idx 0: dropped by tight target_tokens (will be vetoed by PreEvict)
    // - idx 1: superseded by idx 2 via shared state_key
    // - idx 2: latest state_key snapshot (kept)
    let mut req = sample_request(CompactionTrigger::Manual);
    req.target_tokens = 25;
    req.messages = vec![
        json!({"role": "user", "content": "important vetoed message zero with extra padding text to exceed budget"}),
        json!({"role": "assistant", "state_key": "board:main", "content": "old board snapshot"}),
        json!({"role": "assistant", "state_key": "board:main", "content": "latest"}),
    ];

    let result = engine.compact(req);
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    // Verify PreEvict received exact evicted_items (index 0 dropped, index 1 superseded).
    let pre_evict_payload: Value =
        serde_json::from_str(&fs::read_to_string(&pre_evict_in_path).expect("read pre-evict"))
            .expect("parse pre-evict json");
    assert_eq!(pre_evict_payload["schema_version"], 1);
    assert_eq!(pre_evict_payload["event"], "pre-evict");
    assert_eq!(pre_evict_payload["thread_id"], "thr-1");
    assert_eq!(pre_evict_payload["run_id"], "run-1");
    let pre_items = pre_evict_payload["evicted_items"]
        .as_array()
        .expect("evicted_items array");
    assert!(
        pre_items
            .iter()
            .any(|it| it["index"] == 0 && it["action"] == "drop")
    );
    assert!(pre_items.iter().any(|it| {
        it["index"] == 1
            && it["action"] == "supersede"
            && it["state_key"] == "board:main"
            && it["reason"] == "superseded_by:2"
    }));

    // Vetoed message 0 survived verbatim in compacted transcript.
    assert!(
        result.messages.iter().any(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains("important vetoed message zero"))
        }),
        "vetoed message should survive verbatim: {:?}",
        result.messages
    );
    // Pinned summary note from PreEvict survived in compacted transcript.
    assert!(
        result.messages.iter().any(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c == "Pinned note from index 1")
        }),
        "pin_summary should survive: {:?}",
        result.messages
    );

    // PostCompact received only the actually-evicted items (index 0 excluded due to veto,
    // index 1 superseded present).
    let post_payload: Value =
        serde_json::from_str(&fs::read_to_string(&post_in_path).expect("read post-compact"))
            .expect("parse post-compact json");
    let post_items = post_payload["evicted_items"]
        .as_array()
        .expect("post evicted_items array");
    assert!(
        !post_items.iter().any(|it| it["index"] == 0),
        "vetoed index 0 must be excluded from PostCompact.evicted_items"
    );
    assert!(
        post_items
            .iter()
            .any(|it| it["index"] == 1 && it["action"] == "supersede"),
        "superseded index 1 must be present in PostCompact.evicted_items"
    );
    assert_eq!(result.evicted_items.len(), post_items.len());
}

#[test]
fn pre_evict_fail_open_on_timeout_nonzero_exit_and_invalid_json() {
    let dir = TempDir::new().expect("tempdir");

    let timeout_script = dir.path().join("ev-timeout.sh");
    write_executable_script(&timeout_script, "#!/bin/sh\nsleep 5\necho '{}'\n");

    let nonzero_script = dir.path().join("ev-nonzero.sh");
    write_executable_script(&nonzero_script, "#!/bin/sh\necho 'boom' >&2\nexit 17\n");

    let invalid_script = dir.path().join("ev-invalid.sh");
    write_executable_script(&invalid_script, "#!/bin/sh\necho '{not-json'\n");

    let healthy_script = dir.path().join("ev-healthy.sh");
    write_executable_script(
        &healthy_script,
        "#!/bin/sh\necho '{\"veto_indices\":[0]}'\n",
    );

    let env_json = json!([
        {
            "name": "01-timeout",
            "event": "pre-evict",
            "command": timeout_script,
            "timeout_ms": 100
        },
        {
            "name": "02-nonzero",
            "event": "pre-evict",
            "command": nonzero_script,
            "timeout_ms": 1000
        },
        {
            "name": "03-invalid",
            "event": "pre-evict",
            "command": invalid_script,
            "timeout_ms": 1000
        },
        {
            "name": "04-healthy",
            "event": "pre-evict",
            "command": healthy_script,
            "timeout_ms": 1000
        }
    ])
    .to_string();

    let cfg = HookDiscoveryConfig::default().with_hooks_env(env_json);
    let runner = HookRunner::from_config(&cfg);
    let engine = CompactionEngine::with_defaults(runner, ProviderKind::Claude);

    let mut req = sample_request(CompactionTrigger::Auto);
    req.target_tokens = 15;
    let result = engine.compact(req);

    assert_eq!(result.outcome, CompactionOutcome::Applied);
    let report = result
        .pre_evict_report
        .expect("pre_evict_report must be present");
    assert!(report.continue_compaction);
    assert_eq!(report.veto_indices, vec![0]);
    assert_eq!(report.executions.len(), 4);
    assert_eq!(report.executions[0].status, HookStatus::TimedOut);
    assert!(matches!(
        report.executions[1].status,
        HookStatus::NonZeroExit { code: Some(17), .. }
    ));
    assert!(matches!(
        report.executions[2].status,
        HookStatus::InvalidJson { .. }
    ));
    assert_eq!(report.executions[3].status, HookStatus::Ok);
}

#[test]
fn pre_evict_veto_expands_fixed_point_across_multi_tool_group() {
    let dir = TempDir::new().expect("tempdir");
    let pre_evict_dir = dir.path().join("hooks.d/pre-evict");

    // Veto only index 1 (t1's tool_result). The assistant message (index 0) emitted both t1 and t2,
    // and t2's tool_result is at index 2. Fixed-point expansion must pull back index 0 and index 2.
    write_executable_script(
        &pre_evict_dir.join("10-veto-t1.sh"),
        "#!/bin/sh\ncat >/dev/null\necho '{\"veto_indices\":[1]}'\n",
    );

    let cfg = HookDiscoveryConfig::default().with_config_dir(dir.path());
    let runner = HookRunner::from_config(&cfg);
    let engine = CompactionEngine::with_defaults(runner, ProviderKind::Claude);

    let mut req = sample_request(CompactionTrigger::Manual);
    req.target_tokens = 15;
    req.messages = vec![
        json!({
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "a"}},
                {"type": "tool_use", "id": "t2", "name": "read", "input": {"path": "b"}}
            ]
        }),
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "result for t1 with extra padding text"}
            ]
        }),
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t2", "content": "result for t2 with extra padding text"}
            ]
        }),
        json!({"role": "user", "content": "tail"}),
    ];

    let result = engine.compact(req);
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    let has_assistant_multi_tool = result.messages.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("assistant")
            && m.get("content")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.len() == 2)
    });
    let has_t1_result = result.messages.iter().any(|m| {
        m.get("content")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .any(|b| b.get("tool_use_id").and_then(Value::as_str) == Some("t1"))
            })
    });
    let has_t2_result = result.messages.iter().any(|m| {
        m.get("content")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .any(|b| b.get("tool_use_id").and_then(Value::as_str) == Some("t2"))
            })
    });

    assert!(
        has_assistant_multi_tool,
        "assistant message with t1+t2 must be restored"
    );
    assert!(has_t1_result, "vetoed t1 tool_result must be restored");
    assert!(
        has_t2_result,
        "t2 tool_result must be restored via fixed-point expansion: {:?}",
        result.messages
    );
    assert!(
        !result
            .evicted_items
            .iter()
            .any(|it| matches!(it.index, 0..=2)),
        "multi-tool group indices 0..=2 must be removed from evicted_items: {:?}",
        result.evicted_items
    );
}

#[test]
fn truncate_utf8_bytes_respects_multibyte_boundaries() {
    let input = "aé🚀z"; // byte offsets: 'a'=0..1, 'é'=1..3, '🚀'=3..7, 'z'=7..8
    assert_eq!(truncate_utf8_bytes(input, 0), "");
    assert_eq!(truncate_utf8_bytes(input, 1), "a");
    assert_eq!(truncate_utf8_bytes(input, 2), "a");
    assert_eq!(truncate_utf8_bytes(input, 3), "aé");
    assert_eq!(truncate_utf8_bytes(input, 6), "aé");
    assert_eq!(truncate_utf8_bytes(input, 7), "aé🚀");
    assert_eq!(truncate_utf8_bytes(input, 8), "aé🚀z");
    assert_eq!(truncate_utf8_bytes(input, 16), "aé🚀z");

    for max_bytes in 0..=input.len() {
        let out = truncate_utf8_bytes(input, max_bytes);
        assert!(out.len() <= max_bytes);
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());
    }
}

#[test]
fn post_compact_input_omits_empty_evicted_items() {
    let post_in = PostCompactInput {
        schema_version: HOOK_SCHEMA_VERSION_V1,
        event: HookEvent::PostCompact,
        compaction_id: "cmp_01empty".to_owned(),
        session_id: "sess_1".to_owned(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ProviderKind::Claude,
        model: "claude-sonnet".to_owned(),
        trigger: CompactionTrigger::Manual,
        outcome: CompactionOutcome::Applied,
        reason: None,
        tokens_before: 100,
        tokens_after: 50,
        duration_ms: 10,
        cwd: None,
        transcript_path: None,
        compacted_summary: None,
        rehydrate_budget_tokens: None,
        active_skills: Vec::new(),
        evicted_items: Vec::new(),
        metadata: Map::new(),
    };

    let json = serde_json::to_value(&post_in).expect("serialize PostCompactInput");
    assert!(
        json.get("evicted_items").is_none(),
        "empty evicted_items must be omitted: {json}"
    );
    let roundtrip: PostCompactInput =
        serde_json::from_value(json).expect("deserialize PostCompactInput");
    assert!(roundtrip.evicted_items.is_empty());
}
