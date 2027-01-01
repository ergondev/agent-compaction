use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

use agent_compaction::adapters::{
    AnthropicAdapter, GeminiAdapter, OpenAiResponsesAdapter, estimate_value_tokens,
};
use agent_compaction::engine::{CompactionEngine, CompactionRequest, GenericWireAdapter};
use agent_compaction::hooks::{CompactionOutcome, CompactionTrigger, HookRunner, ProviderKind};
use agent_compaction::profiles::CompactionProfile;
use agent_compaction::proxy::{ProxyConfig, ProxyServer, UpstreamUrl};
use serde_json::{Value, json};

fn make_request(
    provider: ProviderKind,
    model: &str,
    target_tokens: u64,
    profile: Option<CompactionProfile>,
    messages: Vec<Value>,
) -> CompactionRequest {
    CompactionRequest {
        compaction_id: None,
        session_id: "v2-profile-test".to_owned(),
        thread_id: Some("thr-v2".to_owned()),
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider,
        model: model.to_owned(),
        trigger: CompactionTrigger::Auto,
        tokens_before: None,
        target_tokens,
        cwd: None,
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: Vec::new(),
        rehydrate_budget_tokens: None,
        profile,
        pinned_context: Vec::new(),
        messages,
    }
}

fn count_role_contract_occurrences(messages: &[Value], needle: &str) -> usize {
    messages
        .iter()
        .filter(|m| m.to_string().contains(needle))
        .count()
}

#[test]
fn inbox_profile_strips_anthropic_thinking_and_chatter_keeps_errors_summary_and_single_contract() {
    let profile = CompactionProfile::builtin("inbox").unwrap();
    let contract = profile.role_contract.clone().unwrap();
    let engine =
        CompactionEngine::with_salience_defaults(HookRunner::default(), Box::new(AnthropicAdapter));

    let messages = vec![
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Summarise deployment status."}]
        }),
        json!({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Long internal reasoning trace that should be stripped in inbox mode."},
                {"type": "redacted_thinking", "data": "opaque-redacted-blob"},
                {"type": "tool_use", "id": "toolu_ok", "name": "read", "input": {"path": "status.json"}}
            ]
        }),
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_ok", "is_error": false, "content": "verbose ok output"}
            ]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Let me check the next step."}]
        }),
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_err", "is_error": true, "content": "FATAL: database connection refused"}
            ]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Final summary: api is healthy, db migration failed."}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Keep watching."}]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Status board updated at 80%."}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Ping when ready."}]
        }),
    ];

    let mut current = messages;
    for round in 1..=3 {
        let result = engine.compact(make_request(
            ProviderKind::Claude,
            "claude-sonnet-4",
            100_000,
            Some(profile.clone()),
            current,
        ));
        assert_eq!(result.outcome, CompactionOutcome::Applied, "round {round}");
        current = result.messages;

        let serialized = Value::Array(current.clone()).to_string();
        assert!(
            !serialized.contains("Long internal reasoning trace"),
            "round {round}: thinking block must be stripped"
        );
        assert!(
            !serialized.contains("opaque-redacted-blob"),
            "round {round}: redacted_thinking block must be stripped"
        );
        assert!(
            !serialized.contains("verbose ok output"),
            "round {round}: non-error intermediate tool result must be stripped"
        );
        assert!(
            serialized.contains("FATAL: database connection refused"),
            "round {round}: tool error (is_error: true) must be preserved"
        );
        assert!(
            serialized.contains("Final summary: api is healthy, db migration failed."),
            "round {round}: final summary must be preserved"
        );
        assert_eq!(
            count_role_contract_occurrences(&current, &contract),
            1,
            "round {round}: ROLE CONTRACT (INBOX) must appear exactly once"
        );
    }
}

#[test]
fn inbox_profile_strips_openai_responses_reasoning_and_gemini_thought_parts() {
    let profile = CompactionProfile::builtin("inbox").unwrap();

    // OpenAI Responses payload with top-level `type: "reasoning"` and intermediate tool calls.
    let responses_engine = CompactionEngine::with_salience_defaults(
        HookRunner::default(),
        Box::new(OpenAiResponsesAdapter),
    );
    let responses_msgs = vec![
        json!({"role": "user", "content": "Check CI status."}),
        json!({
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Internal Responses chain of thought"}]
        }),
        json!({
            "type": "function_call",
            "call_id": "call_ok",
            "name": "list_checks",
            "arguments": "{}"
        }),
        json!({
            "type": "function_call_output",
            "call_id": "call_ok",
            "output": "all 40 lines of verbose ok logs"
        }),
        json!({
            "type": "function_call_output",
            "call_id": "call_err",
            "is_error": true,
            "output": "Build failed: missing symbol"
        }),
        json!({"role": "assistant", "content": "Final summary: 1 build error remaining."}),
        json!({"role": "user", "content": "Keep concise."}),
        json!({"role": "assistant", "content": "CI is red (1 failure)."}),
        json!({"role": "user", "content": "Next?"}),
    ];

    let resp_res = responses_engine.compact(make_request(
        ProviderKind::Codex,
        "gpt-5",
        100_000,
        Some(profile.clone()),
        responses_msgs,
    ));
    let resp_str = Value::Array(resp_res.messages.clone()).to_string();
    assert!(!resp_str.contains("Internal Responses chain of thought"));
    assert!(!resp_str.contains("all 40 lines of verbose ok logs"));
    assert!(resp_str.contains("Build failed: missing symbol"));
    assert!(resp_str.contains("Final summary: 1 build error remaining."));
    assert_eq!(
        count_role_contract_occurrences(&resp_res.messages, "ROLE CONTRACT (INBOX)"),
        1
    );

    // Gemini payload with `thought: true` part.
    let gemini_engine =
        CompactionEngine::with_salience_defaults(HookRunner::default(), Box::new(GeminiAdapter));
    let gemini_msgs = vec![
        json!({"role": "user", "parts": [{"text": "Report sprint status."}]}),
        json!({
            "role": "model",
            "parts": [
                {"thought": true, "text": "Gemini internal thought process to strip"},
                {"text": "Final summary: 3 tasks done, 1 blocked."}
            ]
        }),
        json!({"role": "user", "parts": [{"text": "Thanks."}]}),
        json!({"role": "model", "parts": [{"text": "Updated dashboard."}]}),
    ];

    let gem_res = gemini_engine.compact(make_request(
        ProviderKind::Gemini,
        "gemini-2.5-pro",
        100_000,
        Some(profile),
        gemini_msgs,
    ));
    let gem_str = Value::Array(gem_res.messages.clone()).to_string();
    assert!(!gem_str.contains("Gemini internal thought process to strip"));
    assert!(gem_str.contains("Final summary: 3 tasks done, 1 blocked."));
    assert_eq!(
        count_role_contract_occurrences(&gem_res.messages, "ROLE CONTRACT (INBOX)"),
        1
    );
}

#[test]
fn inbox_orchestrator_and_worker_apply_distinct_budgets_and_preserve_recent() {
    let inbox = CompactionProfile::builtin("inbox").unwrap();
    let orch = CompactionProfile::builtin("orchestrator").unwrap();
    let worker = CompactionProfile::builtin("worker").unwrap();

    // Effective limits on a 400K model window.
    assert_eq!(
        inbox.effective_limits(Some(400_000), 400_000, 240_000),
        (120_000, 60_000)
    );
    assert_eq!(
        orch.effective_limits(Some(400_000), 400_000, 240_000),
        (200_000, 120_000)
    );
    assert_eq!(
        worker.effective_limits(Some(400_000), 400_000, 240_000),
        (312_000, 200_000)
    );

    // Distinct preserve_recent windows.
    assert!(inbox.preserve_recent < orch.preserve_recent);
    assert!(orch.preserve_recent < worker.preserve_recent);

    // Verify engine uses each profile's preserve_recent and reasoning policy.
    let engine = CompactionEngine::with_salience_defaults(
        HookRunner::default(),
        Box::new(GenericWireAdapter::new(ProviderKind::Generic)),
    );
    let mut messages = Vec::new();
    for i in 0..16 {
        messages.push(json!({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": format!("thought-{i} {}", "x".repeat(400))},
                {"type": "text", "text": format!("msg-{i} {}", "y".repeat(200))}
            ]
        }));
    }

    let inbox_res = engine.compact(make_request(
        ProviderKind::Generic,
        "test-model",
        100_000,
        Some(inbox),
        messages.clone(),
    ));
    let orch_res = engine.compact(make_request(
        ProviderKind::Generic,
        "test-model",
        100_000,
        Some(orch),
        messages.clone(),
    ));
    let worker_res = engine.compact(make_request(
        ProviderKind::Generic,
        "test-model",
        100_000,
        Some(worker),
        messages,
    ));

    // Worker keeps thinking verbatim; orchestrator abridges it; inbox strips it.
    let inbox_str = Value::Array(inbox_res.messages).to_string();
    let orch_str = Value::Array(orch_res.messages).to_string();
    let worker_str = Value::Array(worker_res.messages).to_string();

    assert!(!inbox_str.contains("thought-0 "));
    assert!(orch_str.contains("abridged"));
    assert!(worker_str.contains(&format!("thought-0 {}", "x".repeat(400))));
    assert!(inbox_res.tokens_after < orch_res.tokens_after);
    assert!(orch_res.tokens_after < worker_res.tokens_after);
}

#[test]
fn proxy_with_inbox_profile_compacts_at_razor_threshold_on_200k_model() {
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen_bodies);

    let upstream_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let upstream_addr = upstream_listener.local_addr().unwrap();
    thread::spawn(move || {
        if let Ok((mut stream, _)) = upstream_listener.accept() {
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            let mut content_length = 0usize;
            loop {
                line.clear();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(val) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_length = val.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0u8; content_length];
            let _ = reader.read_exact(&mut body);
            if let Ok(json_body) = serde_json::from_slice::<Value>(&body) {
                seen_clone.lock().unwrap().push(json_body);
            }
            let resp_body =
                r#"{"id":"msg_ok","type":"message","content":[{"type":"text","text":"ok"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                resp_body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let upstream_url = UpstreamUrl::parse(&format!("http://{upstream_addr}")).unwrap();
    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream_url);
    cfg.threshold_tokens = 200_000;
    cfg.target_tokens = 120_000;
    cfg.model_context_windows
        .insert("claude-200k".to_owned(), 200_000);
    cfg.profile = Some(CompactionProfile::builtin("inbox").unwrap());

    // On a 200K model window, inbox ratios (40%/20%) beat the 120K/60K caps -> (80K, 40K).
    assert_eq!(
        cfg.effective_limits_for_request(Some(200_000)),
        (80_000, 40_000)
    );

    let handle = ProxyServer::start(cfg).unwrap();
    let proxy_addr = handle.local_addr();

    // Build an Anthropic payload that is ~88K estimated tokens (> 80K inbox trigger on 200K, < 200K default).
    let mut messages = Vec::new();
    for i in 0..36 {
        messages.push(json!({
            "role": if i % 2 == 0 { "user" } else { "assistant" },
            "content": [{"type": "text", "text": format!("turn-{i} {}", "a".repeat(9_600))}]
        }));
    }
    let payload = json!({
        "model": "claude-200k",
        "max_tokens": 1024,
        "messages": messages,
    });
    let payload_bytes = serde_json::to_vec(&payload).unwrap();
    let est_tokens = estimate_value_tokens(&payload);
    assert!(
        est_tokens > 80_000 && est_tokens < 150_000,
        "expected payload between 80K and 150K tokens, got {est_tokens}"
    );

    let mut client = std::net::TcpStream::connect(proxy_addr).unwrap();
    let req = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: {proxy_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload_bytes.len()
    );
    client.write_all(req.as_bytes()).unwrap();
    client.write_all(&payload_bytes).unwrap();
    client.flush().unwrap();

    let mut resp = String::new();
    let _ = client.read_to_string(&mut resp);
    assert!(resp.contains("200 OK"), "unexpected response: {resp}");

    let stats = handle.stats();
    assert_eq!(stats.compactions_triggered, 1);
    assert_eq!(stats.compactions_applied, 1);

    let forwarded = seen_bodies.lock().unwrap();
    assert_eq!(forwarded.len(), 1);
    let forwarded_str = forwarded[0].to_string();
    assert!(forwarded_str.contains("ROLE CONTRACT (INBOX)"));

    handle.shutdown();
}

#[test]
fn inbox_profile_preserves_tool_pair_straddling_keep_recent_boundary() {
    let profile = CompactionProfile::builtin("inbox").unwrap();
    let preserve_recent = profile.preserve_recent;
    let engine =
        CompactionEngine::with_salience_defaults(HookRunner::default(), Box::new(AnthropicAdapter));

    let mut messages = vec![
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Start task."}]
        }),
        json!({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Early thinking to strip."},
                {"type": "tool_use", "id": "toolu_old", "name": "read", "input": {"path": "old.txt"}}
            ]
        }),
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_old", "is_error": false, "content": "old ok output"}
            ]
        }),
        // Right before `keep_recent_from`: tool_use paired with the tool_result inside the tail.
        json!({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Boundary thinking should stay paired with its tool call."},
                {"type": "tool_use", "id": "toolu_boundary", "name": "read", "input": {"path": "boundary.txt"}}
            ]
        }),
        // First message of `keep_recent_from..n`.
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_boundary", "is_error": false, "content": "boundary result payload"}
            ]
        }),
    ];
    for i in 1..preserve_recent {
        messages.push(json!({
            "role": if i % 2 == 1 { "assistant" } else { "user" },
            "content": [{"type": "text", "text": format!("recent-msg-{i}")}]
        }));
    }

    let result = engine.compact(make_request(
        ProviderKind::Claude,
        "claude-sonnet-4",
        100_000,
        Some(profile),
        messages,
    ));
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    let serialized = Value::Array(result.messages).to_string();
    assert!(
        !serialized.contains("old ok output"),
        "non-error intermediate tool pair must be stripped"
    );
    assert!(
        serialized.contains("toolu_boundary") && serialized.contains("boundary.txt"),
        "tool_use straddling keep_recent_from must be preserved"
    );
    assert!(
        serialized.contains("boundary result payload"),
        "paired tool_result inside keep_recent_from must be preserved"
    );
}

#[test]
fn inbox_profile_keeps_user_text_on_mixed_user_message_with_non_error_tool_result() {
    let profile = CompactionProfile::builtin("inbox").unwrap();
    let engine =
        CompactionEngine::with_salience_defaults(HookRunner::default(), Box::new(AnthropicAdapter));

    let messages = vec![
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Initial instruction."}]
        }),
        json!({
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_mixed", "name": "read", "input": {"path": "notes.md"}}
            ]
        }),
        json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_mixed", "is_error": false, "content": "verbose mixed ok output"},
                {"type": "text", "text": "Owner directive: deploy only after staging passes."}
            ]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Final summary: noted."}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Recent 1."}]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Recent 2."}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Recent 3."}]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Recent 4."}]
        }),
    ];

    let result = engine.compact(make_request(
        ProviderKind::Claude,
        "claude-sonnet-4",
        100_000,
        Some(profile),
        messages,
    ));
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    let serialized = Value::Array(result.messages).to_string();
    assert!(
        serialized.contains("Owner directive: deploy only after staging passes."),
        "user text inside a mixed user+tool_result message must be preserved"
    );
    assert!(
        !serialized.contains("verbose mixed ok output"),
        "non-error tool_result block inside a mixed user message must be stripped"
    );
}

#[test]
fn inbox_profile_remaps_and_preserves_hook_protected_indices_across_compaction() {
    use agent_compaction::hooks::{
        DiscoveredHooks, HOOK_SCHEMA_VERSION_V1, HookDefinition, HookEvent, HookSource,
    };
    use std::fs;
    use tempfile::TempDir;

    let tmp = TempDir::new().unwrap();
    let hook_path = tmp.path().join("protect-idx.sh");
    // Protect original index 3 (a short assistant narration / tool trace that inbox would
    // otherwise strip and whose index shifts after indices 1 and 2 are dropped).
    let script = format!(
        r#"#!/bin/sh
cat >/dev/null
printf '{{"schema_version":{HOOK_SCHEMA_VERSION_V1},"decision":"allow","protect_indices":[3]}}\n'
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
        name: "protect-idx".to_owned(),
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

    let messages = vec![
        // idx 0: user prompt
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Track release."}]
        }),
        // idx 1: dropped non-error tool_use
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_drop", "name": "read", "input": {"path": "tmp.log"}}]
        }),
        // idx 2: dropped non-error tool_result
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_drop", "is_error": false, "content": "disposable ok log"}]
        }),
        // idx 3: hook-protected message that shifts to index 1 after idx 1..=2 are dropped.
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}]
        }),
        // idx 4..10: bulky filler messages so salience compaction must drop unprotected turns.
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": format!("bulky-4 {}", "b".repeat(1_600))}]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": format!("bulky-5 {}", "b".repeat(1_600))}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Tail 1."}]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Tail 2."}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "text", "text": "Tail 3."}]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Tail 4."}]
        }),
    ];

    // Tight target forces SalienceCompactionStrategy to drop unprotected middle messages,
    // verifying the remapped hook-protected index survives both prescore and salience passes.
    let result = engine.compact(make_request(
        ProviderKind::Claude,
        "claude-sonnet-4",
        200,
        Some(profile),
        messages,
    ));
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    let serialized = Value::Array(result.messages.clone()).to_string();
    assert!(
        !serialized.contains("disposable ok log"),
        "unprotected non-error tool trace before the protected message should be dropped"
    );
    assert!(
        result.messages.iter().any(|m| {
            m.get("role").and_then(Value::as_str) == Some("assistant")
                && m.get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|blocks| {
                        blocks
                            .iter()
                            .any(|b| b.get("text").and_then(Value::as_str) == Some("ok"))
                    })
        }),
        "hook-protected index 3 must survive prescore transform and salience compaction"
    );
}
