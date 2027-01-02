use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;

use agent_compaction::engine::{
    CompactionError, CompactionPlan, CompactionStrategy, DeterministicOverflowFallback,
    OverflowFallback, TailKeepStrategy, message_matches_protected_tool_id,
};
use agent_compaction::hooks::{
    CompactionTrigger, HookDiscoveryConfig, HookStatus, PinnedContext, ProviderKind,
};
use agent_compaction::pre_compact::{PreCompactOptions, PreCompactOutputFormat, run_pre_compact};
use agent_compaction::scoring::{
    ChainedSalienceScorer, FnScoreCache, GatewayScorerConfig, HeuristicScorer, HttpSalienceScorer,
    REASK_MARGIN, SalienceCompactionStrategy, SalienceConfig, SalienceScorer, ScaleCalibrator,
    ScoreRequest, ScorerConfig, abridge_message, build_atomic_groups,
    compact_deterministic_overflow, fnv1a_64, fold_short_narration, is_mutating_tool_name,
    truncate_tool_result_preserving_failures,
};

#[test]
fn pr1_nit_pinned_context_cost_subtracted_from_target_tokens() {
    let pinned = vec![PinnedContext {
        id: "pin-1".to_owned(),
        text: "P".repeat(200),
    }];
    let messages = vec![
        json!({"role": "user", "content": "A".repeat(160)}),
        json!({"role": "assistant", "content": "B".repeat(160)}),
        json!({"role": "user", "content": "C".repeat(160)}),
    ];

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let target_tokens = 120;
    let plan = CompactionPlan {
        provider: ProviderKind::Generic,
        model: "test",
        trigger: CompactionTrigger::Manual,
        target_tokens,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &pinned,
    };

    let out = TailKeepStrategy.compact(&plan).expect("compact");
    assert!(
        out.tokens_after <= target_tokens,
        "total output ({}) including pinned_context must stay <= target_tokens ({target_tokens})",
        out.tokens_after
    );
    assert_eq!(out.messages[0]["pinned"], true);
}

#[test]
fn pr1_nit_protect_tool_use_ids_uses_exact_id_boundaries() {
    let msg = json!({
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "toolu_123", "name": "bash", "input": {"cmd": "ls"}}
        ]
    });

    let mut only_short = HashSet::new();
    only_short.insert("toolu_1".to_owned());
    assert!(
        !message_matches_protected_tool_id(&msg, &only_short),
        "toolu_1 must NOT over-match toolu_123"
    );

    let mut exact = HashSet::new();
    exact.insert("toolu_123".to_owned());
    assert!(message_matches_protected_tool_id(&msg, &exact));
}

#[test]
fn pr1_nit_hook_status_io_error_is_distinct_from_timed_out() {
    let io_err = HookStatus::IoError {
        error: "ECHILD".to_owned(),
    };
    let timed_out = HookStatus::TimedOut;
    assert_ne!(io_err, timed_out);

    let serialized = serde_json::to_value(&io_err).expect("serialize");
    assert_eq!(serialized["status"], "io_error");
    assert_eq!(serialized["error"], "ECHILD");
    let roundtrip: HookStatus = serde_json::from_value(serialized).expect("deserialize");
    assert_eq!(roundtrip, io_err);
}

#[test]
fn fn_score_cache_respects_reask_margin_and_bounds() {
    let mut cache = FnScoreCache::new(2);
    let k1 = fnv1a_64("clear keep");
    let k2 = fnv1a_64("near keep threshold");
    let k3 = fnv1a_64("clear drop");

    cache.insert(k1, 0.90);
    cache.insert(k2, 0.50 + REASK_MARGIN * 0.5); // within REASK_MARGIN of 0.5

    assert_eq!(cache.get_reusable(k1, 0.5, 0.2), Some(0.90));
    assert_eq!(cache.get_reusable(k2, 0.5, 0.2), None);

    // Inserting a 3rd entry evicts the oldest (k1) because max_entries == 2.
    cache.insert(k3, 0.02);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.get_raw(k1), None);
    assert_eq!(cache.get_reusable(k3, 0.5, 0.2), Some(0.02));
}

#[test]
fn http_salience_scorer_roundtrips_against_local_tcp_server() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
        let mut req_buf = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    req_buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&req_buf[..pos]);
                        let content_len: usize = headers
                            .lines()
                            .find_map(|l| {
                                l.strip_prefix("Content-Length:")
                                    .or_else(|| l.strip_prefix("content-length:"))
                                    .and_then(|v| v.trim().parse().ok())
                            })
                            .unwrap_or(0);
                        if req_buf.len() >= pos + 4 + content_len {
                            break;
                        }
                    }
                }
                Err(_) => break,
            }
        }
        let body = r#"{"scores":{"g0":0.88,"g1":0.12}}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).expect("write response");
        let _ = stream.flush();
    });

    let scorer = HttpSalienceScorer::new(format!("http://{addr}/score")).with_api_key("test-key");
    let scores = scorer
        .score(&ScoreRequest {
            goal: "fix tests".to_owned(),
            candidates: Vec::new(),
        })
        .expect("http score");
    handle.join().expect("server thread");

    assert_eq!(scores.get("g0"), Some(&0.88));
    assert_eq!(scores.get("g1"), Some(&0.12));
}

#[test]
fn mutating_tool_protection_degrades_to_drop_result_only() {
    assert!(is_mutating_tool_name("Edit"));
    assert!(is_mutating_tool_name("Write"));
    assert!(is_mutating_tool_name("mcp__fs__edit_file"));
    assert!(!is_mutating_tool_name("read_file"));

    struct LowScorer;
    impl SalienceScorer for LowScorer {
        fn score(&self, req: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
            Ok(req
                .candidates
                .iter()
                .map(|c| (c.id.clone(), 0.05))
                .collect())
        }
    }

    let messages = vec![
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t_edit", "name": "Edit", "input": {"file_path": "src/lib.rs"}}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t_edit", "content": "OK ".repeat(300)}]
        }),
        json!({"role": "user", "content": "latest prompt"}),
    ];

    let strategy = SalienceCompactionStrategy::new(
        Box::new(LowScorer),
        SalienceConfig {
            preserve_recent: 1,
            ..SalienceConfig::default()
        },
    );

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Claude,
        model: "claude-sonnet",
        trigger: CompactionTrigger::Auto,
        target_tokens: 500,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let out = strategy.compact(&plan).expect("compact");
    // Mutating Edit tool_use must still be present, while its tool_result was degraded to a marker.
    assert!(
        out.messages
            .iter()
            .any(|m| m.to_string().contains("t_edit") && m.to_string().contains("Edit"))
    );
    assert!(out.messages.iter().any(|m| {
        m.to_string()
            .contains("[compacted: dropped tool result for Edit]")
    }));
}

#[test]
fn failure_line_retention_narration_folding_and_no_user_stubbing() {
    let long_output = format!(
        "{}\nerror[E0308]: mismatched types in src/main.rs:12\nFAIL tests/unit.rs\n{}",
        "ok line\n".repeat(100),
        "trailing info\n".repeat(100)
    );
    let truncated = truncate_tool_result_preserving_failures(&long_output, 250);
    assert!(truncated.contains("error[E0308]: mismatched types"));
    assert!(truncated.contains("FAIL tests/unit.rs"));

    // User text is never stubbed, even when abridged.
    let user_msg = json!({"role": "user", "content": "Please keep my exact intent."});
    let abridged_user = abridge_message(&user_msg, 10);
    assert_eq!(abridged_user["content"], "Please keep my exact intent.");

    // Short assistant narration folding collapses boring narration but keeps errors/URLs/questions.
    let narration_msgs = vec![
        json!({"role": "assistant", "content": "Let me look into that."}),
        json!({"role": "assistant", "content": "Checking the next file now."}),
        json!({"role": "assistant", "content": "See https://example.com/pr/2 for details."}),
        json!({"role": "assistant", "content": "Should we keep this?"}),
        json!({"role": "assistant", "content": "Recent tail message."}),
    ];
    let folded = fold_short_narration(narration_msgs, &BTreeSet::new(), 1, 400);
    assert_eq!(folded.len(), 4);
    assert!(
        folded[0]["content"]
            .as_str()
            .unwrap()
            .contains("folded 2 short narration")
    );
    assert!(
        folded[1]["content"]
            .as_str()
            .unwrap()
            .contains("https://example.com/pr/2")
    );
    assert!(
        folded[2]["content"]
            .as_str()
            .unwrap()
            .contains("Should we keep this?")
    );
}

#[test]
fn scale_calibrator_adjusts_estimates_from_provider_usage() {
    let mut cal = ScaleCalibrator::new();
    assert_eq!(cal.calibrate(1_000), 1_000);

    // Provider reports actual usage is 1.5x our raw estimate.
    cal.observe(1_000, 1_500);
    assert_eq!(cal.observations(), 1);
    assert_eq!(cal.calibrate(1_000), 1_500);

    cal.observe(1_000, 1_500);
    assert_eq!(cal.calibrate(2_000), 3_000);
}

#[test]
fn deterministic_overflow_fallback_fits_target_tokens_with_valid_pairs() {
    let mut messages = Vec::new();
    for i in 0..10 {
        messages.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": format!("t_{i}"), "name": "search", "input": {"q": i}}]
        }));
        messages.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": format!("t_{i}"), "content": "R".repeat(600)}]
        }));
    }

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let target_tokens = 300;
    let plan = CompactionPlan {
        provider: ProviderKind::Claude,
        model: "claude-sonnet",
        trigger: CompactionTrigger::Overflow,
        target_tokens,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let out = DeterministicOverflowFallback
        .fallback(&plan)
        .expect("fallback");
    assert!(
        out.tokens_after <= target_tokens,
        "fallback tokens ({}) must fit target_tokens ({target_tokens})",
        out.tokens_after
    );
    assert!(out.compacted_summary.is_some());
}

#[test]
fn interleaved_openai_responses_calls_preserve_original_order() {
    let messages = vec![
        json!({ "type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" }),
        json!({ "type": "function_call", "call_id": "c2", "name": "read_file", "arguments": "{\"path\":\"b.rs\"}" }),
        json!({ "type": "function_call_output", "call_id": "c1", "output": "contents a" }),
        json!({ "type": "function_call_output", "call_id": "c2", "output": "contents b" }),
    ];

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Codex,
        model: "gpt-5",
        trigger: CompactionTrigger::Manual,
        target_tokens: 10_000,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let strategy = SalienceCompactionStrategy::with_heuristic(SalienceConfig {
        preserve_recent: 4,
        ..SalienceConfig::default()
    });
    let out = strategy.compact(&plan).expect("compact");
    let order: Vec<(&str, &str)> = out
        .messages
        .iter()
        .map(|m| {
            (
                m["type"].as_str().unwrap_or(""),
                m["call_id"].as_str().unwrap_or(""),
            )
        })
        .collect();
    assert_eq!(
        order,
        vec![
            ("function_call", "c1"),
            ("function_call", "c2"),
            ("function_call_output", "c1"),
            ("function_call_output", "c2"),
        ]
    );
}

#[test]
fn gemini_model_short_narration_folds_in_gemini_format() {
    let messages = vec![
        json!({ "role": "model", "parts": [{ "text": "Checking step one." }] }),
        json!({ "role": "model", "parts": [{ "text": "Checking step two." }] }),
        json!({ "role": "user", "parts": [{ "text": "Final user prompt." }] }),
    ];

    let protected = BTreeSet::new();
    let folded = fold_short_narration(messages, &protected, 1, 400);
    assert_eq!(folded.len(), 2);
    assert_eq!(folded[0]["role"], "model");
    assert!(folded[0].get("content").is_none());
    let text = folded[0]["parts"][0]["text"].as_str().unwrap_or("");
    assert!(text.contains("folded 2 short narration message(s)"));
    assert_eq!(folded[1]["role"], "user");
}

#[test]
fn deterministic_overflow_4000_messages_completes_linearly() {
    let mut messages = Vec::with_capacity(4_000);
    for idx in 0..4_000 {
        let role = if idx % 2 == 0 { "user" } else { "assistant" };
        messages.push(json!({
            "role": role,
            "content": format!("message-{idx} {}", "token word ".repeat(12))
        }));
    }
    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Generic,
        model: "test-model",
        trigger: CompactionTrigger::Overflow,
        target_tokens: 1_500,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let started = Instant::now();
    let out = compact_deterministic_overflow(&plan, 6, 300);
    let elapsed = started.elapsed();

    assert!(
        elapsed < Duration::from_secs(2),
        "compact_deterministic_overflow on 4,000 messages took {elapsed:?} (expected < 2s)"
    );
    assert!(!out.messages.is_empty());
    assert!(out.messages.len() < messages.len());
    assert!(out.tokens_after <= 1_500);
}

#[test]
fn build_atomic_groups_5000_orphan_tool_results_completes_linearly() {
    let mut messages = Vec::with_capacity(5_001);
    messages.push(json!({"role": "user", "content": "start"}));
    for idx in 0..5_000 {
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("orphan-{idx}"),
            "content": "result output"
        }));
    }
    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();

    let started = Instant::now();
    let groups = build_atomic_groups(&messages, &protect_indices, &protect_ids, 6);
    let elapsed = started.elapsed();

    assert!(
        elapsed < Duration::from_secs(2),
        "build_atomic_groups on 5,000 orphan tool results took {elapsed:?} (expected < 2s)"
    );
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].indices.len(), 5_001);
}

#[test]
fn deterministic_overflow_never_empties_non_empty_messages_when_overhead_exceeds_target() {
    let messages = vec![
        json!({"role": "user", "content": "older turn one ".repeat(40)}),
        json!({"role": "assistant", "content": "older reply ".repeat(40)}),
        json!({"role": "user", "content": "latest user prompt"}),
    ];
    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Generic,
        model: "test-model",
        trigger: CompactionTrigger::Overflow,
        // Simulates overhead_tokens > target_total -> effective_target clamped to 1.
        target_tokens: 1,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let out = compact_deterministic_overflow(&plan, 1, 300);
    // First (root mandate) and last (active request) plain user messages are both protected;
    // the intermediate assistant turn is dropped.
    assert_eq!(out.messages.len(), 2);
    assert_eq!(out.messages[0]["role"], "user");
    assert_eq!(out.messages[0]["content"], "older turn one ".repeat(40));
    assert_eq!(out.messages[1]["role"], "user");
    assert_eq!(out.messages[1]["content"], "latest user prompt");
}

#[test]
fn deterministic_overflow_preserve_recent_zero_never_empties_output() {
    let messages = vec![
        json!({"role": "user", "content": "older turn one ".repeat(40)}),
        json!({"role": "assistant", "content": "older reply ".repeat(40)}),
        json!({"role": "user", "content": "final turn with zero preserve_recent"}),
    ];
    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Generic,
        model: "test-model",
        trigger: CompactionTrigger::Overflow,
        target_tokens: 1,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let out = compact_deterministic_overflow(&plan, 0, 300);
    // First (root mandate) and last (active request) plain user messages are both protected;
    // the intermediate assistant turn is dropped.
    assert_eq!(out.messages.len(), 2);
    assert_eq!(out.messages[0]["content"], "older turn one ".repeat(40));
    assert_eq!(
        out.messages[1]["content"],
        "final turn with zero preserve_recent"
    );
}

#[test]
fn salience_strategy_4000_messages_completes_linearly() {
    let mut messages = Vec::with_capacity(4_000);
    for idx in 0..4_000 {
        let role = if idx % 2 == 0 { "user" } else { "assistant" };
        messages.push(json!({
            "role": role,
            "content": format!("message-{idx} {}", "token word ".repeat(12))
        }));
    }
    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Generic,
        model: "test-model",
        trigger: CompactionTrigger::Auto,
        target_tokens: 1_500,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let strategy = SalienceCompactionStrategy::with_heuristic(SalienceConfig::default());
    let started = Instant::now();
    let out = strategy.compact(&plan).expect("salience compact");
    let elapsed = started.elapsed();

    assert!(
        elapsed < Duration::from_secs(2),
        "SalienceCompactionStrategy::compact on 4,000 messages took {elapsed:?} (expected < 2s)"
    );
    assert!(!out.messages.is_empty());
    assert!(out.messages.len() < messages.len());
}

#[test]
fn salience_strategy_preserve_recent_zero_low_score_preserves_last_group() {
    struct ZeroScorer;
    impl SalienceScorer for ZeroScorer {
        fn score(&self, req: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
            Ok(req.candidates.iter().map(|c| (c.id.clone(), 0.0)).collect())
        }
    }

    let messages = vec![
        json!({"role": "system", "content": "system prompt"}),
        json!({"role": "assistant", "content": "old tool output"}),
        json!({"role": "assistant", "content": "final message with low score"}),
    ];
    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Generic,
        model: "test-model",
        trigger: CompactionTrigger::Auto,
        target_tokens: 1,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let cfg = SalienceConfig {
        preserve_recent: 0,
        enable_narration_folding: false,
        ..SalienceConfig::default()
    };
    let strategy = SalienceCompactionStrategy::new(Box::new(ZeroScorer), cfg);
    let out = strategy.compact(&plan).expect("salience compact");

    assert!(
        out.messages.iter().any(|m| {
            m["content"]
                .as_str()
                .is_some_and(|s| s.contains("final message with low score"))
        }),
        "expected final group to survive even with preserve_recent=0 and score=0.0, got: {:?}",
        out.messages
    );
}

fn spawn_auth_scorer_mock(
    expected_token: &'static str,
    scores_body: &'static str,
) -> (std::net::SocketAddr, thread::JoinHandle<Option<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut req_buf = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    req_buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&req_buf[..pos]);
                        let content_len: usize = headers
                            .lines()
                            .find_map(|l| {
                                l.strip_prefix("Content-Length:")
                                    .or_else(|| l.strip_prefix("content-length:"))
                                    .and_then(|v| v.trim().parse().ok())
                            })
                            .unwrap_or(0);
                        if req_buf.len() >= pos + 4 + content_len {
                            break;
                        }
                    }
                }
                Err(_) => break,
            }
        }

        let headers_end = req_buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or(req_buf.len());
        let headers = String::from_utf8_lossy(&req_buf[..headers_end]);
        let auth_header = headers.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("authorization") {
                Some(v.trim().to_owned())
            } else {
                None
            }
        });

        let expected_auth = format!("Bearer {expected_token}");
        let (status, body) = if auth_header.as_deref() == Some(expected_auth.as_str()) {
            ("200 OK", scores_body)
        } else {
            ("401 Unauthorized", r#"{"error":"unauthorized"}"#)
        };
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(resp.as_bytes()).expect("write response");
        let _ = stream.flush();
        auth_header
    });

    (addr, handle)
}

type RecordedRequests = Vec<(String, Option<String>)>;

fn spawn_same_origin_primary_and_fallback_mock(
    primary_path: &'static str,
    fallback_path: &'static str,
    fallback_scores_body: &'static str,
) -> (std::net::SocketAddr, thread::JoinHandle<RecordedRequests>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let handle = thread::spawn(move || {
        let mut seen = Vec::with_capacity(2);
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept");
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let mut req_buf = Vec::new();
            let mut chunk = [0u8; 1024];
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        req_buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&req_buf[..pos]);
                            let content_len: usize = headers
                                .lines()
                                .find_map(|l| {
                                    l.strip_prefix("Content-Length:")
                                        .or_else(|| l.strip_prefix("content-length:"))
                                        .and_then(|v| v.trim().parse().ok())
                                })
                                .unwrap_or(0);
                            if req_buf.len() >= pos + 4 + content_len {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }

            let headers_end = req_buf
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .unwrap_or(req_buf.len());
            let headers = String::from_utf8_lossy(&req_buf[..headers_end]);
            let req_path = headers
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("")
                .to_owned();
            let auth_header = headers.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                if k.trim().eq_ignore_ascii_case("authorization") {
                    Some(v.trim().to_owned())
                } else {
                    None
                }
            });

            let (status, body) = if req_path == primary_path {
                ("500 Internal Server Error", r#"{"error":"primary failed"}"#)
            } else if req_path == fallback_path {
                ("200 OK", fallback_scores_body)
            } else {
                ("404 Not Found", r#"{"error":"not found"}"#)
            };
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).expect("write response");
            let _ = stream.flush();
            seen.push((req_path, auth_header));
        }
        seen
    });

    (addr, handle)
}

#[test]
fn scorer_config_with_api_key_file_scopes_bearer_header_to_same_origin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let key_path = dir.path().join("scorer.token");
    std::fs::write(&key_path, "top-secret-bearer-token\n").expect("write key");

    // Primary returns 200 with scores when Bearer header matches.
    let (primary_addr, primary_handle) =
        spawn_auth_scorer_mock("top-secret-bearer-token", r#"{"scores":{"t0":0.91}}"#);
    let cfg = ScorerConfig::resolve_with_api_key_file(
        Some(format!("http://{primary_addr}/score")),
        None,
        Some(2_000),
        None,
        Some(key_path.clone()),
    )
    .expect("resolve scorer config");
    assert!(!format!("{cfg:?}").contains("top-secret-bearer-token"));

    let scorer = cfg.build_scorer(None).expect("build scorer");
    let scores = scorer
        .score(&ScoreRequest {
            goal: "verify bearer auth".to_owned(),
            candidates: Vec::new(),
        })
        .expect("score with auth");
    let seen_auth = primary_handle.join().expect("primary server");
    assert_eq!(seen_auth.as_deref(), Some("Bearer top-secret-bearer-token"));
    assert_eq!(scores.get("t0"), Some(&0.91));

    // Same-origin fallback DOES receive the Bearer header when primary fails.
    let (same_origin_addr, same_origin_handle) = spawn_same_origin_primary_and_fallback_mock(
        "/primary",
        "/fallback",
        r#"{"scores":{"t0":0.77}}"#,
    );
    let cfg_same = ScorerConfig::resolve_with_api_key_file(
        Some(format!("http://{same_origin_addr}/primary")),
        Some(format!("http://{same_origin_addr}/fallback")),
        Some(2_000),
        None,
        Some(key_path.clone()),
    )
    .expect("resolve scorer config with same-origin fallback");

    let scorer_same = cfg_same
        .build_scorer(None)
        .expect("build same-origin fallback scorer");
    let scores_same = scorer_same
        .score(&ScoreRequest {
            goal: "verify same-origin fallback bearer auth".to_owned(),
            candidates: Vec::new(),
        })
        .expect("score via same-origin fallback");
    let seen_same = same_origin_handle.join().expect("same-origin server");
    assert_eq!(
        seen_same,
        vec![
            (
                "/primary".to_owned(),
                Some("Bearer top-secret-bearer-token".to_owned()),
            ),
            (
                "/fallback".to_owned(),
                Some("Bearer top-secret-bearer-token".to_owned()),
            ),
        ]
    );
    assert_eq!(scores_same.get("t0"), Some(&0.77));

    // Cross-origin fallback (different port) MUST NOT receive any Authorization header.
    let (bad_primary_addr, bad_primary_handle) =
        spawn_auth_scorer_mock("different-token", r#"{"scores":{"t0":0.01}}"#);
    let listener_cross = TcpListener::bind("127.0.0.1:0").expect("bind cross-origin fallback");
    let cross_addr = listener_cross.local_addr().expect("cross local addr");
    let cross_handle = thread::spawn(move || {
        let (mut stream, _) = listener_cross.accept().expect("accept");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut req_buf = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    req_buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&req_buf[..pos]);
                        let content_len: usize = headers
                            .lines()
                            .find_map(|l| {
                                l.strip_prefix("Content-Length:")
                                    .or_else(|| l.strip_prefix("content-length:"))
                                    .and_then(|v| v.trim().parse().ok())
                            })
                            .unwrap_or(0);
                        if req_buf.len() >= pos + 4 + content_len {
                            break;
                        }
                    }
                }
                Err(_) => break,
            }
        }
        let headers_end = req_buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or(req_buf.len());
        let headers = String::from_utf8_lossy(&req_buf[..headers_end]);
        let auth_header = headers.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("authorization") {
                Some(v.trim().to_owned())
            } else {
                None
            }
        });
        let body = r#"{"scores":{"t0":0.66}}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(resp.as_bytes()).expect("write response");
        let _ = stream.flush();
        auth_header
    });

    let cfg_cross = ScorerConfig::resolve_with_api_key_file(
        Some(format!("http://{bad_primary_addr}/score")),
        Some(format!("http://{cross_addr}/score")),
        Some(2_000),
        None,
        Some(key_path),
    )
    .expect("resolve scorer config with cross-origin fallback");

    let scorer_cross = cfg_cross
        .build_scorer(None)
        .expect("build cross-origin fallback scorer");
    let scores_cross = scorer_cross
        .score(&ScoreRequest {
            goal: "verify cross-origin fallback omits bearer auth".to_owned(),
            candidates: Vec::new(),
        })
        .expect("score via cross-origin fallback");
    assert_eq!(
        bad_primary_handle.join().expect("bad primary").as_deref(),
        Some("Bearer top-secret-bearer-token")
    );
    assert_eq!(cross_handle.join().expect("cross-origin fallback"), None);
    assert_eq!(scores_cross.get("t0"), Some(&0.66));
}

fn spawn_systemone_mock(
    expected_token: &'static str,
) -> (
    std::net::SocketAddr,
    thread::JoinHandle<(String, String, String)>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut req_buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    req_buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&req_buf[..pos]);
                        let content_len: usize = headers
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    v.trim().parse().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        if req_buf.len() >= pos + 4 + content_len {
                            break;
                        }
                    }
                }
                Err(_) => break,
            }
        }

        let headers_end = req_buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or(req_buf.len());
        let headers = String::from_utf8_lossy(&req_buf[..headers_end]).into_owned();
        let raw_body = if headers_end + 4 <= req_buf.len() {
            String::from_utf8_lossy(&req_buf[headers_end + 4..]).into_owned()
        } else {
            String::new()
        };

        let request_line = headers.lines().next().unwrap_or("").to_owned();
        let auth_header = headers.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("authorization") {
                Some(v.trim().to_owned())
            } else {
                None
            }
        });

        let expected_auth = format!("Bearer {expected_token}");
        let (status, body) = if auth_header.as_deref() != Some(expected_auth.as_str()) {
            ("401 Unauthorized", r#"{"error":"unauthorized"}"#.to_owned())
        } else {
            let parsed: serde_json::Value =
                serde_json::from_str(&raw_body).unwrap_or(serde_json::Value::Null);
            let has_model = parsed
                .get("model")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty());
            let state_ok = parsed
                .get("state")
                .and_then(|v| v.as_object())
                .is_some_and(|s| {
                    s.get("goal").and_then(|v| v.as_str()).is_some()
                        && s.get("blocks").and_then(|v| v.as_array()).is_some()
                });
            let questions_ok = parsed
                .get("questions")
                .and_then(|v| v.as_object())
                .zip(
                    parsed
                        .get("state")
                        .and_then(|s| s.get("blocks"))
                        .and_then(|b| b.as_array()),
                )
                .is_some_and(|(questions, blocks)| {
                    blocks.iter().all(|block| {
                        block
                            .get("id")
                            .and_then(|id| id.as_str())
                            .and_then(|id| questions.get(id))
                            .and_then(|q| q.get("type"))
                            .and_then(|t| t.as_str())
                            == Some("noul")
                    })
                });

            if !has_model {
                (
                    "422 Unprocessable Entity",
                    r#"{"error":"must have required property 'model'"}"#.to_owned(),
                )
            } else if !state_ok {
                (
                    "422 Unprocessable Entity",
                    r#"{"error":"must have required property 'state'"}"#.to_owned(),
                )
            } else if !questions_ok {
                (
                    "422 Unprocessable Entity",
                    r#"{"error":"must have required property 'questions'"}"#.to_owned(),
                )
            } else {
                (
                    "200 OK",
                    r#"{"model":"subq-snap-latest","answers":{"g0":{"noul":0.91},"g1":{"noul":0.12}}}"#
                        .to_owned(),
                )
            }
        };

        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(resp.as_bytes()).expect("write response");
        let _ = stream.flush();
        (request_line, headers, raw_body)
    });

    (addr, handle)
}

#[test]
fn systemone_scorer_redacts_secrets_and_parses_noul_answers() {
    for path in ["/v1/systemone", "/gateway/systemone"] {
        let (addr, handle) = spawn_systemone_mock("sys1-token");
        let scorer =
            HttpSalienceScorer::new(format!("http://{addr}{path}")).with_api_key("sys1-token");

        let req = ScoreRequest {
            goal: "fix auth with PASSWORD=super-secret-pass and Bearer tok_1234567890abcdef"
                .to_owned(),
            candidates: vec![
                agent_compaction::ScoreCandidate {
                    id: "g0".to_owned(),
                    content_key: 1,
                    preview: "openai key sk-1234567890abcdefghij leaked".to_owned(),
                    tokens: 24,
                    role: "assistant".to_owned(),
                    is_mutating: true,
                    has_error: false,
                    position_ratio: 0.4,
                },
                agent_compaction::ScoreCandidate {
                    id: "g1".to_owned(),
                    content_key: 2,
                    preview: "github ghp_1234567890abcdefghij123456 token".to_owned(),
                    tokens: 18,
                    role: "user".to_owned(),
                    is_mutating: false,
                    has_error: true,
                    position_ratio: 0.8,
                },
            ],
        };

        let scores = scorer.score(&req).expect("systemone score");
        let (request_line, _headers, raw_body) = handle.join().expect("systemone mock");

        assert!(request_line.starts_with(&format!("POST {path} HTTP/1.1")));
        assert!(!raw_body.contains("super-secret-pass"));
        assert!(!raw_body.contains("tok_1234567890abcdef"));
        assert!(!raw_body.contains("sk-1234567890abcdefghij"));
        assert!(!raw_body.contains("ghp_1234567890abcdefghij123456"));
        assert!(raw_body.contains("[REDACTED]"));
        assert!(raw_body.contains("subq-snap-latest"));
        assert_eq!(scores.get("g0"), Some(&0.91));
        assert_eq!(scores.get("g1"), Some(&0.12));
    }
}

#[test]
fn generic_http_scorer_redacts_secrets_before_post() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut req_buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    req_buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let headers = String::from_utf8_lossy(&req_buf[..pos]);
                        let content_len: usize = headers
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    v.trim().parse().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        if req_buf.len() >= pos + 4 + content_len {
                            break;
                        }
                    }
                }
                Err(_) => break,
            }
        }
        let headers_end = req_buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or(req_buf.len());
        let raw_body = String::from_utf8_lossy(&req_buf[headers_end + 4..]).into_owned();
        let body = r#"{"scores":{"g0":0.66}}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).expect("write response");
        let _ = stream.flush();
        raw_body
    });

    let scorer = HttpSalienceScorer::new(format!("http://{addr}/score"));
    let scores = scorer
        .score(&ScoreRequest {
            goal: "check PASSWORD=super-secret-pass".to_owned(),
            candidates: vec![agent_compaction::ScoreCandidate {
                id: "g0".to_owned(),
                content_key: 1,
                preview: "Bearer tok_1234567890abcdef and sk-1234567890abcdefghij".to_owned(),
                tokens: 12,
                role: "assistant".to_owned(),
                is_mutating: false,
                has_error: false,
                position_ratio: 0.5,
            }],
        })
        .expect("generic score");

    let raw_body = handle.join().expect("server thread");
    assert!(!raw_body.contains("super-secret-pass"));
    assert!(!raw_body.contains("tok_1234567890abcdef"));
    assert!(!raw_body.contains("sk-1234567890abcdefghij"));
    assert!(raw_body.contains("[REDACTED]"));
    assert_eq!(scores.get("g0"), Some(&0.66));
}

fn read_single_http_request(stream: &mut std::net::TcpStream) -> (String, String, String) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut req_buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                req_buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&req_buf[..pos]);
                    let content_len: usize = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                v.trim().parse().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    if req_buf.len() >= pos + 4 + content_len {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }
    let headers_end = req_buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or(req_buf.len());
    let headers = String::from_utf8_lossy(&req_buf[..headers_end]).into_owned();
    let raw_body = if headers_end + 4 <= req_buf.len() {
        String::from_utf8_lossy(&req_buf[headers_end + 4..]).into_owned()
    } else {
        String::new()
    };
    let request_line = headers.lines().next().unwrap_or("").to_owned();
    (request_line, headers, raw_body)
}

fn spawn_capture_server<F>(
    responder: F,
) -> (
    std::net::SocketAddr,
    thread::JoinHandle<(String, String, String)>,
)
where
    F: FnOnce(&str, &str, &str) -> (&'static str, String) + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let (request_line, headers, raw_body) = read_single_http_request(&mut stream);
        let (status, body) = responder(&request_line, &headers, &raw_body);
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(resp.as_bytes()).expect("write response");
        let _ = stream.flush();
        (request_line, headers, raw_body)
    });
    (addr, handle)
}

#[test]
fn salience_strategy_wire_redacts_secrets_across_systemone_generic_and_gateway() {
    let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
    let secrets = [
        "wire-json-pw-991",
        "wire-client-secret-992",
        "sk-wire1234567890abcdefghij",
        "ghp_wire1234567890abcdefghij123456",
        "AKIAIOSFODNN7EXAMPLE",
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
        "wire-x-auth-bearer-993",
        "wire-redis-empty-user-994",
        "wire-url-token-only-995",
        "wire-auth-token-996",
        "wire-cli-token-997",
        "wire-walrus-998",
        "wire-yaml-block-999",
        "xoxa-wire1234567890",
        "wire-goal-secret-000",
    ];

    let tool_output = format!(
        "{{\"password\": \"wire-json-pw-991\", \"client_secret\": \"wire-client-secret-992\"}}\n\
         sk-wire1234567890abcdefghij\n\
         ghp_wire1234567890abcdefghij123456\n\
         AKIAIOSFODNN7EXAMPLE\n\
         {jwt}\n\
         X-Auth-Token: Bearer wire-x-auth-bearer-993\n\
         redis://:wire-redis-empty-user-994@redis.example.com:6379\n\
         https://wire-url-token-only-995@git.example.com/repo\n\
         Authorization: token wire-auth-token-996\n\
         app --token wire-cli-token-997\n\
         password := \"wire-walrus-998\"\n\
         password: |\n  wire-yaml-block-999\n\
         xoxa-wire1234567890"
    );

    let messages = vec![
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t_read", "name": "read_file", "input": {"path": ".env", "api_key": "wire-json-pw-991"}}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t_read", "content": tool_output}]
        }),
        json!({
            "role": "assistant",
            "content": "older summary step"
        }),
        json!({
            "role": "user",
            "content": "fix auth PASSWORD=wire-goal-secret-000"
        }),
    ];

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Claude,
        model: "claude-sonnet",
        trigger: CompactionTrigger::Auto,
        target_tokens: 40,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    // 1. HttpSalienceScorer targeting /v1/systemone
    let (sys1_addr, sys1_handle) = spawn_capture_server(|_req_line, _headers, raw_body| {
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.75}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });
    let sys1_strategy = SalienceCompactionStrategy::new(
        Box::new(
            HttpSalienceScorer::new(format!("http://{sys1_addr}/v1/systemone"))
                .with_api_key("sys1-k"),
        ),
        SalienceConfig {
            preserve_recent: 1,
            ..SalienceConfig::default()
        },
    );
    sys1_strategy.compact(&plan).expect("systemone compact");
    let (_, _, sys1_wire) = sys1_handle.join().expect("sys1 server");
    for s in secrets {
        assert!(
            !sys1_wire.contains(s),
            "/v1/systemone wire leaked secret '{s}': {sys1_wire}"
        );
    }

    // 2. HttpSalienceScorer targeting generic /score
    let (gen_addr, gen_handle) = spawn_capture_server(|_req_line, _headers, raw_body| {
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let cands = parsed["candidates"].as_array().expect("candidates");
        let mut scores = serde_json::Map::new();
        for c in cands {
            let id = c["id"].as_str().expect("id");
            scores.insert(id.to_owned(), json!(0.75));
        }
        ("200 OK", json!({"scores": scores}).to_string())
    });
    let gen_strategy = SalienceCompactionStrategy::new(
        Box::new(HttpSalienceScorer::new(format!("http://{gen_addr}/score"))),
        SalienceConfig {
            preserve_recent: 1,
            ..SalienceConfig::default()
        },
    );
    gen_strategy.compact(&plan).expect("generic compact");
    let (_, _, gen_wire) = gen_handle.join().expect("generic server");
    for s in secrets {
        assert!(
            !gen_wire.contains(s),
            "/score wire leaked secret '{s}': {gen_wire}"
        );
    }

    // 3. GatewayScorer targeting /v1/chat/completions
    let (gw_addr, gw_handle) = spawn_capture_server(|_req_line, _headers, raw_body| {
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let user_content = parsed["messages"][1]["content"].as_str().expect("content");
        let inner: serde_json::Value = serde_json::from_str(user_content).expect("inner json");
        let cands = inner["candidates"].as_array().expect("candidates");
        let mut scores = serde_json::Map::new();
        for c in cands {
            let id = c["id"].as_str().expect("id");
            scores.insert(id.to_owned(), json!(0.75));
        }
        let resp = json!({
            "choices": [{
                "message": {
                    "content": json!({"scores": scores}).to_string()
                }
            }]
        });
        ("200 OK", resp.to_string())
    });
    let gw_scorer = GatewayScorerConfig::new(format!("http://{gw_addr}"), "test-model")
        .with_fallback_to_heuristic(false)
        .build();
    let gw_strategy = SalienceCompactionStrategy::new(
        Box::new(gw_scorer),
        SalienceConfig {
            preserve_recent: 1,
            ..SalienceConfig::default()
        },
    );
    gw_strategy.compact(&plan).expect("gateway compact");
    let (_, _, gw_wire) = gw_handle.join().expect("gateway server");
    for s in secrets {
        assert!(
            !gw_wire.contains(s),
            "/v1/chat/completions wire leaked secret '{s}': {gw_wire}"
        );
    }
}

#[test]
fn run_pre_compact_wire_redacts_secrets_for_systemone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let transcript_path = dir.path().join("session.jsonl");
    let key_path = dir.path().join("scorer.key");
    std::fs::write(&key_path, "precompact-bearer-key\n").expect("write key");

    let transcript = concat!(
        r#"{"role":"user","content":"Deploy service with PASSWORD=precompact-secret-pw1 and redis://:precompact-redis-pw2@cache.example.com"}"#,
        "\n",
        r#"{"role":"assistant","content":"Found token sk-precompact1234567890abcd and X-Auth-Token: Bearer precompact-bearer-val3"}"#,
        "\n",
    );
    std::fs::write(&transcript_path, transcript).expect("write transcript");

    let (addr, handle) = spawn_capture_server(|req_line, headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/systemone HTTP/1.1"));
        assert!(
            headers
                .lines()
                .any(|l| l.eq_ignore_ascii_case("authorization: Bearer precompact-bearer-key"))
        );
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.9}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_path),
        session_id: Some("pre-wire-test".to_owned()),
        scorer_url: Some(format!("http://{addr}/v1/systemone")),
        scorer_api_key_file: Some(key_path),
        state_dir: Some(dir.path().join("state")),
        ..PreCompactOptions::default()
    };
    let discovery = HookDiscoveryConfig::default();
    let out = run_pre_compact(opts, &discovery, None).expect("run_pre_compact");
    let (_, _, wire_body) = handle.join().expect("server");

    for secret in [
        "precompact-secret-pw1",
        "precompact-redis-pw2",
        "sk-precompact1234567890abcd",
        "precompact-bearer-val3",
    ] {
        assert!(
            !wire_body.contains(secret),
            "run_pre_compact wire leaked '{secret}': {wire_body}"
        );
    }
    assert!(wire_body.contains("[REDACTED]"));
    assert!(out.contains("\"kept_count\": 2"));
}

#[test]
fn systemone_rejects_401_422_and_incomplete_answers_with_clean_fallback() {
    let sample_req = || ScoreRequest {
        goal: "check fallback".to_owned(),
        candidates: vec![
            agent_compaction::ScoreCandidate {
                id: "g0".to_owned(),
                content_key: 1,
                preview: "block zero".to_owned(),
                tokens: 10,
                role: "assistant".to_owned(),
                is_mutating: true,
                has_error: false,
                position_ratio: 0.2,
            },
            agent_compaction::ScoreCandidate {
                id: "g1".to_owned(),
                content_key: 2,
                preview: "block one".to_owned(),
                tokens: 10,
                role: "user".to_owned(),
                is_mutating: false,
                has_error: true,
                position_ratio: 0.8,
            },
        ],
    };

    // 1. HTTP 401 (bad/missing bearer token)
    let (addr_401, h_401) = spawn_systemone_mock("expected-token");
    let scorer_401 = HttpSalienceScorer::new(format!("http://{addr_401}/v1/systemone"))
        .with_api_key("wrong-token");
    let err_401 = scorer_401.score(&sample_req()).unwrap_err();
    h_401.join().expect("401 mock");
    assert!(err_401.to_string().contains("401"));

    // 2. HTTP 422
    let (addr_422, h_422) = spawn_capture_server(|_, _, _| {
        (
            "422 Unprocessable Entity",
            r#"{"error":"invalid schema"}"#.to_owned(),
        )
    });
    let scorer_422 = HttpSalienceScorer::new(format!("http://{addr_422}/v1/systemone"));
    let err_422 = scorer_422.score(&sample_req()).unwrap_err();
    h_422.join().expect("422 mock");
    assert!(err_422.to_string().contains("422"));

    // 3. Incomplete answers: empty {}, null noul, and missing candidate ID -> Err + fallback to HeuristicScorer
    for bad_body in [
        r#"{"answers":{}}"#,
        r#"{"answers":{"g0":{"noul":null},"g1":{"noul":0.5}}}"#,
        r#"{"answers":{"g0":{"noul":0.8}}}"#,
    ] {
        let body_owned = bad_body.to_owned();
        let (addr_inc, h_inc) = spawn_capture_server(move |_, _, _| ("200 OK", body_owned));
        let scorer_inc = HttpSalienceScorer::new(format!("http://{addr_inc}/v1/systemone"));
        let err = scorer_inc.score(&sample_req()).unwrap_err();
        h_inc.join().expect("incomplete mock");
        assert!(
            err.to_string().contains("systemone"),
            "expected systemone error for {bad_body}, got: {err}"
        );

        let body_owned_2 = bad_body.to_owned();
        let (addr_fb, h_fb) = spawn_capture_server(move |_, _, _| ("200 OK", body_owned_2));
        let chained = ChainedSalienceScorer::new(vec![
            Box::new(HttpSalienceScorer::new(format!(
                "http://{addr_fb}/v1/systemone"
            ))),
            Box::new(HeuristicScorer),
        ]);
        let fallback_scores = chained.score(&sample_req()).expect("fallback to heuristic");
        h_fb.join().expect("fallback mock");
        assert!(fallback_scores.contains_key("g0"));
        assert!(fallback_scores.contains_key("g1"));
    }
}

#[test]
fn run_pre_compact_redacts_secret_straddling_preview_truncation_cut() {
    let dir = tempfile::tempdir().expect("tempdir");
    let transcript_path = dir.path().join("straddle.jsonl");

    // Pad 308 bytes so `sk-1234567890abcdefghij` straddles the 320-byte preview cut:
    // without pre-truncation redaction, truncating at 320 bytes would leave `sk-123456789`,
    // which is too short for `SK_KEY_RE` to catch afterwards.
    let padding = "a".repeat(308);
    let straddling_secret = "sk-1234567890abcdefghij";
    let line = json!({
        "role": "assistant",
        "content": format!("{padding} {straddling_secret} trailing")
    });
    std::fs::write(&transcript_path, format!("{line}\n")).expect("write transcript");

    let (addr, handle) = spawn_capture_server(|_req_line, _headers, raw_body| {
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let cands = parsed["candidates"].as_array().expect("candidates");
        let mut scores = serde_json::Map::new();
        for c in cands {
            let id = c["id"].as_str().expect("id");
            scores.insert(id.to_owned(), json!(0.85));
        }
        ("200 OK", json!({"scores": scores}).to_string())
    });

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_path),
        session_id: Some("pre-straddle-test".to_owned()),
        scorer_url: Some(format!("http://{addr}/score")),
        state_dir: Some(dir.path().join("state")),
        ..PreCompactOptions::default()
    };
    let discovery = HookDiscoveryConfig::default();
    let _ = run_pre_compact(opts, &discovery, None).expect("run_pre_compact");
    let (_, _, wire_body) = handle.join().expect("server");

    assert!(
        !wire_body.contains("sk-123456"),
        "truncated secret prefix leaked across 320-byte cut: {wire_body}"
    );
    assert!(
        wire_body.contains("[REDACTED]"),
        "expected [REDACTED] in wire payload: {wire_body}"
    );
}

#[test]
fn gateway_scorer_direct_score_redacts_secrets_in_score_request() {
    let (addr, handle) = spawn_capture_server(|req_line, _headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/chat/completions HTTP/1.1"));
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let user_content = parsed["messages"][1]["content"].as_str().expect("content");
        let inner: serde_json::Value = serde_json::from_str(user_content).expect("inner json");
        let cands = inner["candidates"].as_array().expect("candidates");
        let mut scores = serde_json::Map::new();
        for c in cands {
            let id = c["id"].as_str().expect("id");
            scores.insert(id.to_owned(), json!(0.82));
        }
        let resp = json!({
            "choices": [{
                "message": {
                    "content": json!({"scores": scores}).to_string()
                }
            }]
        });
        ("200 OK", resp.to_string())
    });

    let scorer = GatewayScorerConfig::new(format!("http://{addr}"), "test-model")
        .with_fallback_to_heuristic(false)
        .build();

    let req = ScoreRequest {
        goal: "debug Authorization: direct_gw_goal_secret".to_owned(),
        candidates: vec![agent_compaction::ScoreCandidate {
            id: "g0".to_owned(),
            content_key: 1,
            preview: "os.environ[\"API_KEY\"] = \"direct_gw_preview_secret\"".to_owned(),
            tokens: 16,
            role: "assistant PASSWORD=direct_gw_role_secret".to_owned(),
            is_mutating: false,
            has_error: false,
            position_ratio: 0.5,
        }],
    };

    let scores = scorer.score(&req).expect("gateway direct score");
    let (_, _, wire_body) = handle.join().expect("server");

    for leaked in [
        "direct_gw_goal_secret",
        "direct_gw_preview_secret",
        "direct_gw_role_secret",
    ] {
        assert!(
            !wire_body.contains(leaked),
            "GatewayScorer::score leaked '{leaked}': {wire_body}"
        );
    }
    assert!(wire_body.contains("[REDACTED]"));
    assert_eq!(scores.get("g0"), Some(&0.82));
}

#[test]
fn run_pre_compact_systemone_redacts_embedded_json_and_line_numbered_yaml_in_mixed_turn() {
    let dir = tempfile::tempdir().expect("tempdir");
    let transcript_path = dir.path().join("mixed_turn.jsonl");

    let mixed_goal = "Inspect config:\n{\"credentials\":{\"user\":\"a\",\"value\":\"mixed-goal-json-secret\"}}\n     1\tpassword: |\n     2\t  mixed-goal-yaml-secret";
    let mixed_content = concat!(
        "$ cat c.json\n",
        "{\"credentials\":{\"user\":\"a\",\"value\":\"mixed-block-json-secret\"}}\n",
        "     1\tpassword: |\n",
        "     2\t  mixed-block-yaml-secret\n",
        "     3\thost: safe.example.com"
    );

    let line1 = json!({"role": "user", "content": mixed_goal});
    let line2 = json!({"role": "assistant", "content": mixed_content});
    std::fs::write(&transcript_path, format!("{line1}\n{line2}\n")).expect("write transcript");

    let (addr, handle) = spawn_capture_server(|req_line, _headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/systemone HTTP/1.1"));
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.85}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_path),
        session_id: Some("pre-mixed-turn-test".to_owned()),
        scorer_url: Some(format!("http://{addr}/v1/systemone")),
        state_dir: Some(dir.path().join("state")),
        ..PreCompactOptions::default()
    };
    let discovery = HookDiscoveryConfig::default();
    let _ = run_pre_compact(opts, &discovery, None).expect("run_pre_compact");
    let (_, _, wire_body) = handle.join().expect("server");

    let parsed: serde_json::Value = serde_json::from_str(&wire_body).expect("parse wire json");
    let goal = parsed["state"]["goal"].as_str().expect("state.goal");
    let blocks = parsed["state"]["blocks"].as_array().expect("state.blocks");

    for secret in [
        "mixed-goal-json-secret",
        "mixed-goal-yaml-secret",
        "mixed-block-json-secret",
        "mixed-block-yaml-secret",
    ] {
        assert!(
            !goal.contains(secret),
            "state.goal leaked '{secret}': {goal}"
        );
        for b in blocks {
            let text = b["text"].as_str().unwrap_or("");
            assert!(
                !text.contains(secret),
                "state.blocks[].text leaked '{secret}': {text}"
            );
        }
    }
    assert!(wire_body.contains("[REDACTED]"));
}

#[test]
fn wire_systemone_redacts_all_r4_findings_in_run_pre_compact_and_salience_strategy() {
    let secrets = [
        "R4_1_COMMA_SEC",
        "R4_1_AMP_SEC",
        "R4_1_SEMI_SEC",
        "R4_1_BRACE_SEC",
        "R4_1_PIPE_SEC",
        "R4_1_BSLASH_SEC",
        "R4_1_ARR_K1",
        "R4_1_ARR_SEC",
        "R4_2_GOAL_NEXTLINE_SEC",
        "R4_2_BLOCK_NEXTLINE_SEC",
        "R4_3_CRED_USER",
        "R4_3_CRED_VAL_SEC",
        "R4_3_SECRETS_DB_SEC",
        "R4_4_AFTER_LOGS_SEC",
        "dG9wLXNlY3JldA",
        "R4_5_LOGIN_PASS_SEC",
        "R4_SF_DIFF_YAML_SEC",
        "R4_SF_GREP_YAML_SEC",
        "R4_SF_ARROW_YAML_SEC",
        "R4_SF_ESCAPED_JSON_SEC",
    ];

    let goal_payload = concat!(
        "Fix auth:\n",
        "password:\n  R4_2_GOAL_NEXTLINE_SEC\n",
        "password: dG9wLXNlY3JldA==\n",
        "login password: R4_5_LOGIN_PASS_SEC host=db1\n",
        "password: abc,R4_1_COMMA_SEC\n",
        "credentials: {\"user\":\"R4_3_CRED_USER\",\"value\":\"R4_3_CRED_VAL_SEC\"}\n",
    );

    let block_payload = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}{}",
        "password: abc&R4_1_AMP_SEC",
        "password: abc;R4_1_SEMI_SEC",
        "password: abc}R4_1_BRACE_SEC",
        "password: abc|R4_1_PIPE_SEC",
        r"password: abc\nR4_1_BSLASH_SEC",
        r#"api_keys: ["R4_1_ARR_K1","R4_1_ARR_SEC"]"#,
        "password:\n  R4_2_BLOCK_NEXTLINE_SEC",
        r#"secrets={"db":"one two R4_3_SECRETS_DB_SEC"}"#,
        "+password: |\n+  R4_SF_DIFF_YAML_SEC",
        "12:password: |\n13:  R4_SF_GREP_YAML_SEC",
        "1→password: |\n2→  R4_SF_ARROW_YAML_SEC",
        r#"log: {\"credentials\":{\"value\":\"R4_SF_ESCAPED_JSON_SEC\"}}"#,
        "[2027-01-02T00:00:00Z] INFO ok\n".repeat(70),
        "{\"a\":1}\n".repeat(70),
        r#"{"name":"API_KEY","value":"R4_4_AFTER_LOGS_SEC"}"#,
    );

    // 1. Wire-level check through run_pre_compact -> /v1/systemone
    let dir = tempfile::tempdir().expect("tempdir");
    let transcript_path = dir.path().join("r4_wire.jsonl");
    let l1 = json!({"role": "user", "content": goal_payload});
    let l2 = json!({"role": "assistant", "content": block_payload});
    std::fs::write(&transcript_path, format!("{l1}\n{l2}\n")).expect("write transcript");

    let (pre_addr, pre_handle) = spawn_capture_server(|req_line, _headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/systemone HTTP/1.1"));
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.8}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_path),
        session_id: Some("r4-wire-test".to_owned()),
        scorer_url: Some(format!("http://{pre_addr}/v1/systemone")),
        state_dir: Some(dir.path().join("state")),
        ..PreCompactOptions::default()
    };
    let discovery = HookDiscoveryConfig::default();
    let _ = run_pre_compact(opts, &discovery, None).expect("run_pre_compact");
    let (_, _, pre_wire) = pre_handle.join().expect("pre server");
    let pre_parsed: serde_json::Value = serde_json::from_str(&pre_wire).expect("parse pre wire");
    let pre_goal = pre_parsed["state"]["goal"].as_str().expect("state.goal");
    let pre_blocks = pre_parsed["state"]["blocks"]
        .as_array()
        .expect("state.blocks");
    for secret in secrets {
        assert!(
            !pre_goal.contains(secret),
            "run_pre_compact state.goal leaked '{secret}': {pre_goal}"
        );
        for b in pre_blocks {
            let text = b["text"].as_str().unwrap_or("");
            assert!(
                !text.contains(secret),
                "run_pre_compact state.blocks[].text leaked '{secret}': {text}"
            );
        }
    }
    assert!(pre_wire.contains("[REDACTED]"));

    // 2. Wire-level check through SalienceCompactionStrategy -> /v1/systemone
    // Split block_payload into chunks so every R4 case fits inside MAX_PREVIEW_BYTES without
    // relying on truncation to hide any trailing secret.
    let messages = vec![
        json!({
            "role": "assistant",
            "content": concat!(
                "password: abc&R4_1_AMP_SEC\n",
                "password: abc;R4_1_SEMI_SEC\n",
                "password: abc}R4_1_BRACE_SEC\n",
                "password: abc|R4_1_PIPE_SEC\n",
                "password: abc\\nR4_1_BSLASH_SEC\n",
                "api_keys: [\"R4_1_ARR_K1\",\"R4_1_ARR_SEC\"]\n",
                "password:\n  R4_2_BLOCK_NEXTLINE_SEC\n",
                "secrets={\"db\":\"one two R4_3_SECRETS_DB_SEC\"}\n",
                "+password: |\n+  R4_SF_DIFF_YAML_SEC\n",
                "12:password: |\n13:  R4_SF_GREP_YAML_SEC\n",
                "1→password: |\n2→  R4_SF_ARROW_YAML_SEC\n",
                "log: {\\\"credentials\\\":{\\\"value\\\":\\\"R4_SF_ESCAPED_JSON_SEC\\\"}}"
            )
        }),
        json!({
            "role": "assistant",
            "content": format!(
                "{}{}{}",
                "[1]\n".repeat(70),
                "{\"a\":1}\n".repeat(70),
                r#"{"name":"API_KEY","value":"R4_4_AFTER_LOGS_SEC"}"#
            )
        }),
        json!({
            "role": "user",
            "content": goal_payload
        }),
    ];

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Claude,
        model: "claude-sonnet",
        trigger: CompactionTrigger::Auto,
        target_tokens: 40,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let (strat_addr, strat_handle) = spawn_capture_server(|req_line, _headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/systemone HTTP/1.1"));
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.7}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });

    let strategy = SalienceCompactionStrategy::new(
        Box::new(HttpSalienceScorer::new(format!(
            "http://{strat_addr}/v1/systemone"
        ))),
        SalienceConfig {
            preserve_recent: 1,
            ..SalienceConfig::default()
        },
    );
    strategy.compact(&plan).expect("salience compact");
    let (_, _, strat_wire) = strat_handle.join().expect("strat server");
    let strat_parsed: serde_json::Value =
        serde_json::from_str(&strat_wire).expect("parse strat wire");
    let strat_goal = strat_parsed["state"]["goal"].as_str().expect("state.goal");
    let strat_blocks = strat_parsed["state"]["blocks"]
        .as_array()
        .expect("state.blocks");
    assert!(!strat_blocks.is_empty());
    for secret in secrets {
        assert!(
            !strat_goal.contains(secret),
            "SalienceCompactionStrategy state.goal leaked '{secret}': {strat_goal}"
        );
        for b in strat_blocks {
            let text = b["text"].as_str().unwrap_or("");
            assert!(
                !text.contains(secret),
                "SalienceCompactionStrategy state.blocks[].text leaked '{secret}': {text}"
            );
        }
    }
    assert!(strat_wire.contains("[REDACTED]"));
}

#[test]
fn wire_systemone_redacts_all_r5_findings_in_run_pre_compact_and_salience_strategy() {
    let b64_43 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU";
    let secrets = [
        "R5_1_NPM_TAIL_SEC",
        "R5_1_GLPAT_TAIL_SEC",
        "R5_1_BEARER_TAIL_SEC",
        "R5_1_B64URL_TAIL_SEC",
        "R5_1_LIST_TAIL_SEC",
        "R5_2_FINAL_PW_SEC",
        "R5_2_STATIC_TOK_SEC",
        "R5_2_LET_SEC_VAL",
        "R5_2_VAR_KEY_SEC",
        "R5_2_VAL_PW_SEC",
        "R5_3_ACCESS_TOK_SEC",
        "R5_3_REFRESH_TOK_SEC",
        "R5_3_AUTH_TOK_SEC",
        "R5_3_SESSION_TOK_SEC",
        "R5_3_API_TOK_SEC",
        "R5_3_PRIV_KEY_SEC",
        "R5_3_NESTED_SESS_SEC",
        "R5_3_DB_PASS_SEC",
        "R5_3_ENV_DB_PASS_SEC",
        "R5_SF_YAML_LIST_SEC",
        "R5_SF_DB_PASS_NL_SEC",
        "R5_SF_YAML_TAG_SEC",
        "R5_SF_YAML_ANCHOR_SEC",
        "R5_SF_GREP_NA_SEC",
        "R5_SF_ARG_ARR_SEC",
    ];

    let goal_payload = concat!(
        "Debug R5:\n",
        "password=npm_abcdefgh!R5_1_NPM_TAIL_SEC\n",
        "final password: R5_2_FINAL_PW_SEC host=db1\n",
        "{\"accessToken\":\"R5_3_ACCESS_TOK_SEC\",\"DB_PASS\":\"R5_3_DB_PASS_SEC\"}\n",
    );

    let r5_block_1 = format!(
        concat!(
            "API_TOKENS=glpat-aaaaaaaaaa,R5_1_GLPAT_TAIL_SEC\n",
            "secret=Bearer abc:R5_1_BEARER_TAIL_SEC\n",
            "api_key: {b64}-R5_1_B64URL_TAIL_SEC\n",
            "api_keys: glpat-aaaaaaaaaa, R5_1_LIST_TAIL_SEC\n",
        ),
        b64 = b64_43
    );

    let r5_block_2 = concat!(
        "static token: R5_2_STATIC_TOK_SEC host=db1\n",
        "let secret: R5_2_LET_SEC_VAL host=db1\n",
        "var api_key: R5_2_VAR_KEY_SEC host=db1\n",
        "val password: R5_2_VAL_PW_SEC host=db1\n",
    );

    let r5_block_3 = concat!(
        r#"{"refreshToken":"R5_3_REFRESH_TOK_SEC","authToken":"R5_3_AUTH_TOK_SEC"}"#,
        "\n",
        r#"{"sessionToken":"R5_3_SESSION_TOK_SEC","apiToken":"R5_3_API_TOK_SEC"}"#,
        "\n",
        r#"{"privateKey":"R5_3_PRIV_KEY_SEC","Result":{"SessionToken":"R5_3_NESTED_SESS_SEC"}}"#,
        "\n",
        r#"{"name":"DB_PASS","value":"R5_3_ENV_DB_PASS_SEC"}"#,
    );

    let r5_block_4 = concat!(
        "api_keys:\n- k1\n- R5_SF_YAML_LIST_SEC\n",
        "db_pass:\n  R5_SF_DB_PASS_NL_SEC\n",
        "password: !!binary |\n  R5_SF_YAML_TAG_SEC\n",
        "password: &a |\n  R5_SF_YAML_ANCHOR_SEC\n",
        "12:password: |\n13-  R5_SF_GREP_NA_SEC\n",
        r#"["app","--password","R5_SF_ARG_ARR_SEC"]"#,
    );

    // 1. Wire-level check through run_pre_compact -> /v1/systemone
    let dir = tempfile::tempdir().expect("tempdir");
    let transcript_path = dir.path().join("r5_wire.jsonl");
    let lines = [
        json!({"role": "user", "content": goal_payload}),
        json!({"role": "assistant", "content": r5_block_1}),
        json!({"role": "assistant", "content": r5_block_2}),
        json!({"role": "assistant", "content": r5_block_3}),
        json!({"role": "assistant", "content": r5_block_4}),
    ];
    let transcript = lines
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&transcript_path, transcript).expect("write transcript");

    let (pre_addr, pre_handle) = spawn_capture_server(|req_line, _headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/systemone HTTP/1.1"));
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.8}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_path),
        session_id: Some("r5-wire-test".to_owned()),
        scorer_url: Some(format!("http://{pre_addr}/v1/systemone")),
        state_dir: Some(dir.path().join("state")),
        ..PreCompactOptions::default()
    };
    let discovery = HookDiscoveryConfig::default();
    let _ = run_pre_compact(opts, &discovery, None).expect("run_pre_compact");
    let (_, _, pre_wire) = pre_handle.join().expect("pre server");
    let pre_parsed: serde_json::Value = serde_json::from_str(&pre_wire).expect("parse pre wire");
    let pre_goal = pre_parsed["state"]["goal"].as_str().expect("state.goal");
    let pre_blocks = pre_parsed["state"]["blocks"]
        .as_array()
        .expect("state.blocks");
    assert!(!pre_blocks.is_empty());
    for secret in secrets {
        assert!(
            !pre_goal.contains(secret),
            "run_pre_compact R5 state.goal leaked '{secret}': {pre_goal}"
        );
        for b in pre_blocks {
            let text = b["text"].as_str().unwrap_or("");
            assert!(
                !text.contains(secret),
                "run_pre_compact R5 state.blocks[].text leaked '{secret}': {text}"
            );
        }
    }
    assert!(pre_wire.contains("[REDACTED]"));

    // 2. Wire-level check through SalienceCompactionStrategy -> /v1/systemone
    let messages = vec![
        json!({"role": "assistant", "content": r5_block_1}),
        json!({"role": "assistant", "content": r5_block_2}),
        json!({"role": "assistant", "content": r5_block_3}),
        json!({"role": "assistant", "content": r5_block_4}),
        json!({"role": "user", "content": goal_payload}),
    ];

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Claude,
        model: "claude-sonnet",
        trigger: CompactionTrigger::Auto,
        target_tokens: 40,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let (strat_addr, strat_handle) = spawn_capture_server(|req_line, _headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/systemone HTTP/1.1"));
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.7}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });

    let strategy = SalienceCompactionStrategy::new(
        Box::new(HttpSalienceScorer::new(format!(
            "http://{strat_addr}/v1/systemone"
        ))),
        SalienceConfig {
            preserve_recent: 1,
            ..SalienceConfig::default()
        },
    );
    strategy.compact(&plan).expect("salience compact");
    let (_, _, strat_wire) = strat_handle.join().expect("strat server");
    let strat_parsed: serde_json::Value =
        serde_json::from_str(&strat_wire).expect("parse strat wire");
    let strat_goal = strat_parsed["state"]["goal"].as_str().expect("state.goal");
    let strat_blocks = strat_parsed["state"]["blocks"]
        .as_array()
        .expect("state.blocks");
    assert!(!strat_blocks.is_empty());
    for secret in secrets {
        assert!(
            !strat_goal.contains(secret),
            "SalienceCompactionStrategy R5 state.goal leaked '{secret}': {strat_goal}"
        );
        for b in strat_blocks {
            let text = b["text"].as_str().unwrap_or("");
            assert!(
                !text.contains(secret),
                "SalienceCompactionStrategy R5 state.blocks[].text leaked '{secret}': {text}"
            );
        }
    }
    assert!(strat_wire.contains("[REDACTED]"));
}

#[test]
fn wire_systemone_redacts_all_r6_findings_in_run_pre_compact_and_salience_strategy() {
    let secrets = [
        "R6_1_MYTYPE_SEC",
        "R6_1_SQLNULL_SEC",
        "R6_1_PTRSTR_SEC",
        "R6_1_AWSSTR_SEC",
        "R6_1_TYPESSTR_SEC",
        "R6_1_SLICE_SEC",
        "R6_1_MAP_SEC",
        "R6_1_ARR4_SEC",
        "R6_1_BYTES_SEC",
        "R6_1_OPT_SPACE_SEC",
        "R6_1_ANY_ARR_SEC",
        "R6_SF_PASSPHRASE_SEC",
        "R6_SF_TOK_PROD_SEC",
        "R6_SF_OPENAI_KEY_SEC",
        "R6_SF_TOKENS_ARR_SEC",
        "R6_SF_ABS_GREP_SEC",
        "R6_SF_MIXED_K8S_SEC",
        "R6_SF_CLI_DBPW_SEC",
        "R6_SF_ARR_CSEC",
    ];

    let goal_payload = concat!(
        "Debug R6:\n",
        "var password MyType = \"R6_1_MYTYPE_SEC\"\n",
        "var apiKey *string = aws.String(\"R6_1_AWSSTR_SEC\")\n",
        "let password: Option<&str> = Some(\"correct horse R6_1_OPT_SPACE_SEC\");\n",
    );

    let r6_block_1 = concat!(
        "var password sql.NullString = \"R6_1_SQLNULL_SEC\"\n",
        "var token *string = \"R6_1_PTRSTR_SEC\"\n",
        "var token types.String = \"R6_1_TYPESSTR_SEC\"\n",
        "var apiKeys []string = []string{\"a\",\"R6_1_SLICE_SEC\"}\n",
        "var tokens map[string]string = map[string]string{\"a\": \"R6_1_MAP_SEC\"}\n",
        "var password [4]byte = \"R6_1_ARR4_SEC\"\n",
        "var jwtSecret []byte = []byte(\"my R6_1_BYTES_SEC phrase\")\n",
        "const apiKeys: any = ['k1', 'R6_1_ANY_ARR_SEC']\n",
    );

    let r6_block_2 = concat!(
        r#"{"ssh_passphrase":"R6_SF_PASSPHRASE_SEC","TOKEN_PROD":"R6_SF_TOK_PROD_SEC"}"#,
        "\n",
        r#"{"openaiKey":"R6_SF_OPENAI_KEY_SEC","tokens":["R6_SF_TOKENS_ARR_SEC"]}"#,
        "\n",
        "/etc/app/c.yaml:12:password: |\n/etc/app/c.yaml-13-  R6_SF_ABS_GREP_SEC\n",
        "12:- name: API_KEY\n13-  value: R6_SF_MIXED_K8S_SEC\n",
        "app --db-password=R6_SF_CLI_DBPW_SEC\n",
        r#"["app","--client-secret","R6_SF_ARR_CSEC"]"#,
    );

    // 1. Wire-level check through run_pre_compact -> /v1/systemone
    let dir = tempfile::tempdir().expect("tempdir");
    let transcript_path = dir.path().join("r6_wire.jsonl");
    let lines = [
        json!({"role": "user", "content": goal_payload}),
        json!({"role": "assistant", "content": r6_block_1}),
        json!({"role": "assistant", "content": r6_block_2}),
    ];
    let transcript = lines
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&transcript_path, transcript).expect("write transcript");

    let (pre_addr, pre_handle) = spawn_capture_server(|req_line, _headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/systemone HTTP/1.1"));
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.8}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });

    let opts = PreCompactOptions {
        format: PreCompactOutputFormat::Json,
        transcript: Some(transcript_path),
        session_id: Some("r6-wire-test".to_owned()),
        scorer_url: Some(format!("http://{pre_addr}/v1/systemone")),
        state_dir: Some(dir.path().join("state")),
        ..PreCompactOptions::default()
    };
    let discovery = HookDiscoveryConfig::default();
    let _ = run_pre_compact(opts, &discovery, None).expect("run_pre_compact");
    let (_, _, pre_wire) = pre_handle.join().expect("pre server");
    let pre_parsed: serde_json::Value = serde_json::from_str(&pre_wire).expect("parse pre wire");
    let pre_goal = pre_parsed["state"]["goal"].as_str().expect("state.goal");
    let pre_blocks = pre_parsed["state"]["blocks"]
        .as_array()
        .expect("state.blocks");
    assert!(!pre_blocks.is_empty());
    for secret in secrets {
        assert!(
            !pre_goal.contains(secret),
            "run_pre_compact R6 state.goal leaked '{secret}': {pre_goal}"
        );
        for b in pre_blocks {
            let text = b["text"].as_str().unwrap_or("");
            assert!(
                !text.contains(secret),
                "run_pre_compact R6 state.blocks[].text leaked '{secret}': {text}"
            );
        }
    }
    assert!(pre_wire.contains("[REDACTED]"));

    // 2. Wire-level check through SalienceCompactionStrategy -> /v1/systemone
    let messages = vec![
        json!({"role": "assistant", "content": r6_block_1}),
        json!({"role": "assistant", "content": r6_block_2}),
        json!({"role": "user", "content": goal_payload}),
    ];

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Claude,
        model: "claude-sonnet",
        trigger: CompactionTrigger::Auto,
        target_tokens: 40,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let (strat_addr, strat_handle) = spawn_capture_server(|req_line, _headers, raw_body| {
        assert!(req_line.starts_with("POST /v1/systemone HTTP/1.1"));
        let parsed: serde_json::Value = serde_json::from_str(raw_body).expect("json");
        let blocks = parsed["state"]["blocks"].as_array().expect("blocks");
        let questions = parsed["questions"].as_object().expect("questions");
        let mut answers = serde_json::Map::new();
        for b in blocks {
            let id = b["id"].as_str().expect("id");
            assert_eq!(questions[id]["type"], "noul");
            answers.insert(id.to_owned(), json!({"noul": 0.7}));
        }
        (
            "200 OK",
            json!({"model": "subq-snap-latest", "answers": answers}).to_string(),
        )
    });

    let strategy = SalienceCompactionStrategy::new(
        Box::new(HttpSalienceScorer::new(format!(
            "http://{strat_addr}/v1/systemone"
        ))),
        SalienceConfig {
            preserve_recent: 1,
            ..SalienceConfig::default()
        },
    );
    strategy.compact(&plan).expect("salience compact");
    let (_, _, strat_wire) = strat_handle.join().expect("strat server");
    let strat_parsed: serde_json::Value =
        serde_json::from_str(&strat_wire).expect("parse strat wire");
    let strat_goal = strat_parsed["state"]["goal"].as_str().expect("state.goal");
    let strat_blocks = strat_parsed["state"]["blocks"]
        .as_array()
        .expect("state.blocks");
    assert!(!strat_blocks.is_empty());
    for secret in secrets {
        assert!(
            !strat_goal.contains(secret),
            "SalienceCompactionStrategy R6 state.goal leaked '{secret}': {strat_goal}"
        );
        for b in strat_blocks {
            let text = b["text"].as_str().unwrap_or("");
            assert!(
                !text.contains(secret),
                "SalienceCompactionStrategy R6 state.blocks[].text leaked '{secret}': {text}"
            );
        }
    }
    assert!(strat_wire.contains("[REDACTED]"));
}
