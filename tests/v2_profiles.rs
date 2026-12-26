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

    // Effective limits on a 200K model window.
    assert_eq!(
        inbox.effective_limits(Some(200_000), 200_000, 120_000),
        (60_000, 24_000)
    );
    assert_eq!(
        orch.effective_limits(Some(200_000), 200_000, 120_000),
        (100_000, 55_000)
    );
    assert_eq!(
        worker.effective_limits(Some(200_000), 200_000, 120_000),
        (156_000, 100_000)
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

    // Even with a 200K model window and 200K global threshold, inbox caps proactive trigger at 60K.
    assert_eq!(
        cfg.effective_limits_for_request(Some(200_000)),
        (60_000, 24_000)
    );

    let handle = ProxyServer::start(cfg).unwrap();
    let proxy_addr = handle.local_addr();

    // Build an Anthropic payload that is ~75K estimated tokens (> 60K inbox cap, < 200K default).
    let mut messages = Vec::new();
    for i in 0..30 {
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
        est_tokens > 60_000 && est_tokens < 150_000,
        "expected payload between 60K and 150K tokens, got {est_tokens}"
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
