use std::collections::{BTreeSet, HashMap};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
use std::thread;
use std::time::Duration;

use agent_compaction::{
    BuiltinProfile, CompactionOutcome, CompactionRequest, CompactionTrigger, Compactor,
    EvictionAction, GatewayScorerConfig, HttpSalienceScorer, PinSummary, PostCompactCallback,
    PostCompactInput, PostCompactOutput, PreEvictCallback, PreEvictInput, PreEvictOutput,
    ProviderKind, RehydrateBlock, SalienceConfig, SalienceScorer, ScoreCandidate, ScoreRequest,
};
use serde_json::{Value, json};

/// Minimal dependency-free executor for polling `Compactor::compact` in tests.
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    fn clone(ptr: *const ()) -> RawWaker {
        RawWaker::new(ptr, &VTABLE)
    }
    fn wake(_: *const ()) {}
    fn wake_by_ref(_: *const ()) {}
    fn drop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, wake, wake_by_ref, drop);

    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
    let mut cx = Context::from_waker(&waker);
    let mut pinned = std::pin::pin!(future);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::yield_now(),
        }
    }
}

struct RecordingScorer {
    calls: Mutex<usize>,
    score_value: f64,
}

impl SalienceScorer for RecordingScorer {
    fn score(
        &self,
        request: &ScoreRequest,
    ) -> Result<HashMap<String, f64>, agent_compaction::CompactionError> {
        *self.calls.lock().unwrap() += 1;
        Ok(request
            .candidates
            .iter()
            .map(|c| (c.id.clone(), self.score_value))
            .collect())
    }
}

struct VetoFirstCallback {
    seen_items: Mutex<usize>,
    veto_index: usize,
}

impl PreEvictCallback for VetoFirstCallback {
    fn name(&self) -> &str {
        "in_proc_veto"
    }

    fn on_pre_evict(&self, input: &PreEvictInput) -> PreEvictOutput {
        *self.seen_items.lock().unwrap() += input.evicted_items.len();
        PreEvictOutput {
            veto_indices: vec![self.veto_index],
            pin_summaries: vec![PinSummary {
                index: self.veto_index,
                summary: "Preserved via in-process PreEvict veto.".to_owned(),
            }],
            categorise: Vec::new(),
            continue_compaction: true,
        }
    }
}

struct RecordingPostCompact {
    evicted_counts: Mutex<Vec<usize>>,
}

impl PostCompactCallback for RecordingPostCompact {
    fn name(&self) -> &str {
        "in_proc_post_observer"
    }

    fn on_post_compact(&self, input: &PostCompactInput) -> PostCompactOutput {
        self.evicted_counts
            .lock()
            .unwrap()
            .push(input.evicted_items.len());
        PostCompactOutput {
            rehydrate_blocks: vec![RehydrateBlock {
                id: "rehydrate:observer".to_owned(),
                role: "system".to_owned(),
                text: "Observer confirmed compaction.".to_owned(),
            }],
            reload_skills: Vec::new(),
        }
    }
}

fn spawn_mock_http_server(
    status_line: &'static str,
    response_body: &'static str,
    delay: Duration,
) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}");

    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept client");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut buf = [0u8; 8192];
        let n = stream.read(&mut buf).unwrap_or(0);
        let captured = String::from_utf8_lossy(&buf[..n]).into_owned();

        if !delay.is_zero() {
            thread::sleep(delay);
        }

        let resp = format!(
            "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
            response_body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        captured
    });

    (url, handle)
}

#[test]
fn facade_end_to_end_profiles_superseding_scorer_and_in_process_callbacks() {
    let scorer = Arc::new(RecordingScorer {
        calls: Mutex::new(0),
        score_value: 0.05,
    });
    let pre_evict = Arc::new(VetoFirstCallback {
        seen_items: Mutex::new(0),
        veto_index: 2,
    });
    let post_compact = Arc::new(RecordingPostCompact {
        evicted_counts: Mutex::new(Vec::new()),
    });

    let mut orch_profile = BuiltinProfile::Orchestrator.into_profile();
    orch_profile.preserve_recent = 1;

    let compactor = Compactor::builder()
        .with_profile(orch_profile)
        .with_salience_config(SalienceConfig {
            keep_threshold: 0.8,
            abridge_threshold: 0.4,
            preserve_recent: 1,
            abridge_chars: 120,
            narration_max_chars: 200,
            enable_narration_folding: false,
        })
        .with_scorer(scorer.clone())
        .with_live_state_superseding(true)
        .with_in_process_pre_evict(pre_evict.clone())
        .with_in_process_post_compact(post_compact.clone())
        .build()
        .expect("build compactor");

    let messages = vec![
        json!({
            "role": "assistant",
            "metadata": { "state_key": "board:status" },
            "content": "Status v1: 10% complete"
        }),
        json!({
            "role": "assistant",
            "metadata": { "state_key": "board:status" },
            "content": "Status v2: 80% complete"
        }),
        json!({
            "role": "assistant",
            "content": "Important decision about database migrations that the veto callback keeps."
        }),
        json!({
            "role": "assistant",
            "content": "Old noisy check that can be dropped."
        }),
        json!({
            "role": "user",
            "content": "Final active instruction."
        }),
    ];

    let req = CompactionRequest::builder()
        .messages(messages)
        .provider(ProviderKind::Claude)
        .model("claude-sonnet-4")
        .session_id("sess-1")
        .thread_id("thr-1")
        .parent_thread_id("thr-0")
        .run_id("run-1")
        .project("demo-project")
        .trigger(CompactionTrigger::Auto)
        .token_budget(4_000)
        .state_key_override("active:goal")
        .build();

    assert_eq!(
        req.messages
            .last()
            .and_then(|m| m["metadata"]["state_key"].as_str()),
        Some("active:goal")
    );

    let result = block_on(compactor.compact(req)).expect("compact succeeds");
    assert_eq!(result.outcome, CompactionOutcome::Applied);

    // Keyed state superseding removed v1 and kept v2.
    assert_eq!(result.superseded.len(), 1);
    assert_eq!(result.superseded[0].state_key, "board:status");
    assert!(result.messages.iter().any(|m| {
        m["content"]
            .as_str()
            .is_some_and(|c| c.contains("Status v2"))
    }));
    assert!(!result.messages.iter().any(|m| {
        m["content"]
            .as_str()
            .is_some_and(|c| c.contains("Status v1"))
    }));

    // Custom scorer ran.
    assert!(*scorer.calls.lock().unwrap() >= 1);

    // In-process PreEvict vetoed index 2 and injected its pin summary.
    assert!(*pre_evict.seen_items.lock().unwrap() >= 1);
    assert!(result.pre_evict_report.is_some());
    assert!(result.messages.iter().any(|m| {
        m["content"]
            .as_str()
            .is_some_and(|c| c.contains("database migrations"))
    }));
    assert!(result.messages.iter().any(|m| {
        m["content"]
            .as_str()
            .is_some_and(|c| c.contains("in-process PreEvict veto"))
    }));

    // In-process PostCompact observed evicted items and rehydrated a block.
    assert_eq!(post_compact.evicted_counts.lock().unwrap().len(), 1);
    assert!(
        result
            .rehydrate_blocks
            .iter()
            .any(|b| b.id == "rehydrate:observer")
    );
    assert!(
        result
            .evicted_items
            .iter()
            .any(|item| item.action == EvictionAction::Supersede
                && item.state_key.as_deref() == Some("board:status"))
    );
}

#[test]
fn facade_supports_inbox_worker_profiles_and_state_only_pass() {
    let inbox = Compactor::builder()
        .with_builtin_profile(BuiltinProfile::Inbox)
        .build()
        .expect("build inbox compactor");
    let worker = Compactor::builder()
        .with_builtin_profile(BuiltinProfile::Worker)
        .build()
        .expect("build worker compactor");

    assert_eq!(inbox.profile().unwrap().name, "inbox");
    assert_eq!(worker.profile().unwrap().name, "worker");

    let messages: Vec<Value> = vec![
        json!({"role": "assistant", "state_key": "k1", "content": "old"}),
        json!({"role": "assistant", "state_key": "k1", "content": "new"}),
        json!({"role": "user", "content": "keep me"}),
    ];

    let sup = inbox.supersede_live_state_only(&messages, &BTreeSet::new());
    assert_eq!(sup.messages.len(), 2);
    assert_eq!(sup.superseded.len(), 1);
    assert_eq!(sup.superseded[0].state_key, "k1");
    assert_eq!(sup.live_entries.len(), 1);
}

#[test]
fn facade_resolves_custom_profile_from_profile_dir() {
    let dir = tempfile::tempdir().unwrap();
    let profile_path = dir.path().join("compact-fast.json");
    let custom = json!({
        "name": "compact-fast",
        "level": "aggressive",
        "threshold_ratio": 0.5,
        "target_ratio": 0.25,
        "threshold_tokens_cap": 50000,
        "target_tokens_cap": 20000,
        "preserve_recent": 3,
        "reasoning_policy": "strip_thinking_and_tool_traces",
        "role_contract": "ROLE CONTRACT (FAST): Keep only essentials.",
        "strip_chatter": true,
        "supersede_keyed_state": true,
        "protect_latest_state_blocks": true
    });
    std::fs::write(&profile_path, serde_json::to_string(&custom).unwrap()).unwrap();

    let compactor = Compactor::builder()
        .with_profile_dir(dir.path())
        .build()
        .unwrap();
    let loaded = compactor.resolve_profile("compact-fast").unwrap();
    assert_eq!(loaded.name, "compact-fast");
    assert_eq!(loaded.preserve_recent, 3);
}

#[test]
fn gateway_scorer_parses_openai_compatible_response_and_sends_bearer_token() {
    let response_json =
        r#"{"choices":[{"message":{"content":"{\"scores\":{\"g0\":0.91,\"g1\":0.12}}"}}]}"#;
    let (url, handle) = spawn_mock_http_server("HTTP/1.1 200 OK", response_json, Duration::ZERO);

    let scorer = HttpSalienceScorer::for_gateway(&url, "scorer-model", Some("test-api-key"));
    let req = ScoreRequest {
        goal: "fix bug".to_owned(),
        candidates: vec![
            ScoreCandidate {
                id: "g0".to_owned(),
                content_key: 1,
                preview: "error stack trace".to_owned(),
                tokens: 50,
                role: "tool".to_owned(),
                is_mutating: false,
                has_error: true,
                position_ratio: 0.4,
            },
            ScoreCandidate {
                id: "g1".to_owned(),
                content_key: 2,
                preview: "ok thanks".to_owned(),
                tokens: 10,
                role: "assistant".to_owned(),
                is_mutating: false,
                has_error: false,
                position_ratio: 0.1,
            },
        ],
    };

    let scores = scorer.score(&req).expect("gateway scorer returns scores");
    let captured = handle.join().unwrap();
    assert!(captured.starts_with("POST /v1/chat/completions HTTP/1.1"));
    assert!(captured.contains("Authorization: Bearer test-api-key"));
    assert!((scores["g0"] - 0.91).abs() < 1e-6);
    assert!((scores["g1"] - 0.12).abs() < 1e-6);
}

#[test]
fn gateway_scorer_falls_back_to_heuristic_on_http_500_and_timeout() {
    let req = ScoreRequest {
        goal: "deploy service".to_owned(),
        candidates: vec![ScoreCandidate {
            id: "g0".to_owned(),
            content_key: 10,
            preview: "deploy service failed with error".to_owned(),
            tokens: 40,
            role: "user".to_owned(),
            is_mutating: true,
            has_error: true,
            position_ratio: 0.9,
        }],
    };

    // HTTP 500 fallback
    let (url_500, h_500) = spawn_mock_http_server(
        "HTTP/1.1 500 Internal Server Error",
        r#"{"error":"boom"}"#,
        Duration::ZERO,
    );
    let scorer_500 = GatewayScorerConfig::new(url_500, "scorer-model")
        .with_timeout(Duration::from_millis(500))
        .build();
    let fallback_scores = scorer_500.score(&req).expect("falls back on HTTP 500");
    let _ = h_500.join();
    assert!(fallback_scores.contains_key("g0"));
    assert!(fallback_scores["g0"] > 0.5);

    // Timeout fallback
    let (url_slow, h_slow) = spawn_mock_http_server(
        "HTTP/1.1 200 OK",
        r#"{"choices":[{"message":{"content":"{\"scores\":{\"g0\":0.1}}"}}]}"#,
        Duration::from_millis(300),
    );
    let scorer_timeout = GatewayScorerConfig::new(url_slow, "scorer-model")
        .with_timeout(Duration::from_millis(50))
        .build();
    let timeout_scores = scorer_timeout.score(&req).expect("falls back on timeout");
    let _ = h_slow.join();
    assert!(timeout_scores.contains_key("g0"));
    assert!(timeout_scores["g0"] > 0.5);
}
