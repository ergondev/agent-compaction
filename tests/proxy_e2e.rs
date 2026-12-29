use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tempfile::TempDir;

use agent_compaction::engine::{
    CompactionError, CompactionPlan, CompactionStrategy, StrategyOutput,
};
use agent_compaction::hooks::{HookDiscoveryConfig, ProviderKind};
use agent_compaction::profiles::CompactionProfile;
use agent_compaction::proxy::{ProxyConfig, ProxyMode, ProxyServer, UpstreamUrl};
use agent_compaction::telemetry::{CompactionTelemetryEvent, TelemetrySink};

fn write_executable_script(path: &Path, body: &str) {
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
    let mut perms = fs::metadata(&tmp_path).expect("stat script").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&tmp_path, perms).expect("chmod +x");
    fs::rename(&tmp_path, path).expect("atomically rename hook script");
}

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

struct MockUpstream {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<RecordedRequest>>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl MockUpstream {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&RecordedRequest, &mut TcpStream) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock upstream");
        let addr = listener.local_addr().expect("mock addr");
        let shutdown = Arc::new(AtomicBool::new(false));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let handler = Arc::new(handler);

        let s_flag = Arc::clone(&shutdown);
        let rec_clone = Arc::clone(&recorded);
        let thread = thread::spawn(move || {
            for conn in listener.incoming() {
                if s_flag.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(mut stream) = conn {
                    if s_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    let req = read_simple_http_request(&mut stream);
                    if let Some(req) = req {
                        rec_clone.lock().unwrap().push(req.clone());
                        handler(&req, &mut stream);
                    }
                }
            }
        });

        Self {
            addr,
            shutdown,
            recorded,
            thread: Some(thread),
        }
    }

    fn url(&self) -> UpstreamUrl {
        UpstreamUrl::parse(&format!("http://{}", self.addr)).expect("upstream url")
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.recorded.lock().unwrap().clone()
    }
}

impl Drop for MockUpstream {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn read_simple_http_request(stream: &mut TcpStream) -> Option<RecordedRequest> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut first_line = String::new();
    if reader.read_line(&mut first_line).ok()? == 0 {
        return None;
    }
    let trimmed = first_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.splitn(3, ' ');
    let method = parts.next()?.to_owned();
    let target = parts.next()?.to_owned();

    let mut headers = Vec::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            let k = k.trim().to_owned();
            let v = v.trim().to_owned();
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.parse().unwrap_or(0);
            }
            headers.push((k, v));
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).ok()?;
    }

    Some(RecordedRequest {
        method,
        target,
        headers,
        body,
    })
}

fn send_raw_http(addr: SocketAddr, raw_request: &[u8]) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).expect("connect proxy");
    stream.write_all(raw_request).expect("write request");
    stream.flush().expect("flush request");

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).expect("read status");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status token")
        .parse()
        .expect("status u16");

    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).expect("read header");
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }

    let mut body = Vec::new();
    reader.read_to_end(&mut body).expect("read body");
    (status, headers, body)
}

fn send_post_json(
    addr: SocketAddr,
    path: &str,
    session_id: &str,
    payload: &Value,
) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let body = serde_json::to_vec(payload).expect("serialize payload");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nX-Session-Id: {session_id}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut bytes = req.into_bytes();
    bytes.extend_from_slice(&body);
    send_raw_http(addr, &bytes)
}

fn make_large_openai_payload(turns: usize) -> Value {
    let mut messages = vec![json!({"role": "system", "content": "You are a helpful assistant."})];
    for idx in 0..turns {
        let role = if idx % 2 == 0 { "user" } else { "assistant" };
        let filler = format!("turn-{idx} {}", "alpha beta gamma delta ".repeat(25));
        messages.push(json!({"role": role, "content": filler}));
    }
    json!({
        "model": "gpt-test",
        "messages": messages,
        "temperature": 0.2
    })
}

#[test]
fn proxy_passthrough_and_sse_streaming() {
    let upstream = MockUpstream::start(|req, stream| {
        if req.target.starts_with("/v1/events") {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.flush();
            let _ = stream.write_all(b"data: chunk-1\n\n");
            let _ = stream.flush();
            thread::sleep(Duration::from_millis(20));
            let _ = stream.write_all(b"data: chunk-2\n\n");
            let _ = stream.flush();
        } else {
            let resp_body = format!("echo:{} {}", req.method, req.target);
            let resp = format!(
                "HTTP/1.1 201 Created\r\nContent-Type: text/plain\r\nX-Upstream: ok\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_body.len(),
                resp_body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    let handle = ProxyServer::start(cfg).expect("start proxy");

    // 1. GET passthrough with query string and hop-by-hop header stripping.
    let raw_get = b"GET /health?verbose=1 HTTP/1.1\r\nHost: localhost\r\nX-Custom: abc\r\nKeep-Alive: timeout=5\r\nConnection: close\r\n\r\n";
    let (status, headers, body) = send_raw_http(handle.local_addr(), raw_get);
    assert_eq!(status, 201);
    assert_eq!(String::from_utf8_lossy(&body), "echo:GET /health?verbose=1");
    assert!(
        headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("x-upstream") && v == "ok")
    );

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 1);
    assert!(
        recorded[0]
            .headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("x-custom") && v == "abc")
    );
    assert!(
        !recorded[0]
            .headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("keep-alive"))
    );

    // 2. SSE streaming passthrough.
    let raw_sse = b"GET /v1/events HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    let (sse_status, sse_headers, sse_body) = send_raw_http(handle.local_addr(), raw_sse);
    assert_eq!(sse_status, 200);
    assert!(sse_headers
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("content-type") && v.contains("text/event-stream")));
    assert_eq!(
        String::from_utf8_lossy(&sse_body),
        "data: chunk-1\n\ndata: chunk-2\n\n"
    );

    handle.shutdown();
}

#[test]
fn proxy_threshold_compaction_with_hooks_and_telemetry() {
    let dir = TempDir::new().expect("tempdir");
    let pre_dir = dir.path().join("hooks.d").join("pre-compact");
    let post_dir = dir.path().join("hooks.d").join("post-compact");
    fs::create_dir_all(&pre_dir).unwrap();
    fs::create_dir_all(&post_dir).unwrap();

    let pre_hook = pre_dir.join("10-protect.sh");
    write_executable_script(
        &pre_hook,
        "#!/usr/bin/env sh\ncat >/dev/null\necho '{\"decision\":\"allow\",\"protect_indices\":[1],\"metadata\":{\"from_pre\":true}}'\n",
    );

    let post_hook = post_dir.join("10-rehydrate.sh");
    write_executable_script(
        &post_hook,
        "#!/usr/bin/env sh\ncat >/dev/null\necho '{\"rehydrate_blocks\":[{\"id\":\"post-note\",\"role\":\"user\",\"text\":\"rehydrated-marker\"}]}'\n",
    );

    let log_path = dir.path().join("telemetry.jsonl");

    let upstream = MockUpstream::start(|_req, stream| {
        let body = r#"{"ok":true}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.provider = ProviderKind::Codex;
    cfg.threshold_tokens = 300;
    cfg.target_tokens = 250;
    cfg.hook_discovery = HookDiscoveryConfig::default().with_config_dir(dir.path());
    cfg.telemetry = Some(Arc::new(TelemetrySink::new(&log_path, "t3.compaction/v1")));

    let handle = ProxyServer::start(cfg).expect("start proxy");

    let payload = make_large_openai_payload(14);
    let orig_len = payload["messages"].as_array().unwrap().len();
    let (status, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-1",
        &payload,
    );
    assert_eq!(status, 200);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 1);
    let forwarded: Value = serde_json::from_slice(&recorded[0].body).expect("forwarded json");
    let forwarded_msgs = forwarded["messages"].as_array().unwrap();

    // Compaction reduced message count and preserved protected index 1 + PostCompact rehydration.
    assert!(forwarded_msgs.len() < orig_len);
    assert!(
        forwarded_msgs
            .iter()
            .any(|m| m["content"].as_str().is_some_and(|s| s.contains("turn-0")))
    );
    assert!(
        forwarded_msgs
            .iter()
            .any(|m| m["content"].as_str() == Some("rehydrated-marker"))
    );

    let stats = handle.stats();
    assert_eq!(stats.compactions_triggered, 1);
    assert_eq!(stats.compactions_applied, 1);

    // Verify JSONL telemetry event was recorded.
    let log_raw = fs::read_to_string(&log_path).expect("read telemetry log");
    let lines: Vec<&str> = log_raw.lines().collect();
    assert_eq!(lines.len(), 1);
    let event: CompactionTelemetryEvent = serde_json::from_str(lines[0]).expect("parse event");
    assert_eq!(event.schema, "t3.compaction/v1");
    assert_eq!(event.session_id, "sess-1");
    assert_eq!(event.model, "gpt-test");
    assert_eq!(event.rehydrated_count, 1);
    assert!(event.tokens_after <= event.tokens_before);

    handle.shutdown();
}

#[test]
fn proxy_prefix_cache_splicing_across_consecutive_turns() {
    let upstream = MockUpstream::start(|_req, stream| {
        let body = r#"{"ok":true}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 800;
    cfg.target_tokens = 300;
    let handle = ProxyServer::start(cfg).expect("start proxy");

    // Turn 1: exceeds threshold -> compacted and cached in PrefixCache.
    let turn1 = make_large_openai_payload(14);
    let (status1, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-splice",
        &turn1,
    );
    assert_eq!(status1, 200);

    // Turn 2: original Turn 1 prefix + 2 short new messages -> splices cached prefix without re-compacting!
    let mut turn2 = turn1.clone();
    {
        let msgs = turn2["messages"].as_array_mut().unwrap();
        msgs.push(json!({"role": "user", "content": "follow-up question"}));
        msgs.push(json!({"role": "assistant", "content": "follow-up answer"}));
    }
    let (status2, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-splice",
        &turn2,
    );
    assert_eq!(status2, 200);

    let stats = handle.stats();
    assert_eq!(stats.compactions_triggered, 1);
    assert_eq!(stats.compactions_applied, 1);
    assert_eq!(stats.prefix_cache_hits, 1);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);
    let turn1_fwd: Value = serde_json::from_slice(&recorded[0].body).unwrap();
    let turn2_fwd: Value = serde_json::from_slice(&recorded[1].body).unwrap();
    let len1 = turn1_fwd["messages"].as_array().unwrap().len();
    let msgs2 = turn2_fwd["messages"].as_array().unwrap();
    assert_eq!(msgs2.len(), len1 + 2);
    assert_eq!(msgs2[msgs2.len() - 2]["content"], "follow-up question");
    assert_eq!(msgs2[msgs2.len() - 1]["content"], "follow-up answer");

    handle.shutdown();
}

struct SlowStrategy {
    delay: Duration,
}

impl CompactionStrategy for SlowStrategy {
    fn compact(&self, plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
        thread::sleep(self.delay);
        Ok(StrategyOutput {
            messages: plan.messages.to_vec(),
            tokens_after: 1,
            compacted_summary: None,
        })
    }
}

#[test]
fn proxy_inline_wait_ceiling_fails_open_without_stalling() {
    let upstream = MockUpstream::start(|_req, stream| {
        let body = r#"{"ok":true}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 100;
    cfg.target_tokens = 50;
    cfg.inline_wait_ms = 40;
    cfg.strategy_factory = Some(Arc::new(|| {
        Box::new(SlowStrategy {
            delay: Duration::from_millis(350),
        })
    }));

    let handle = ProxyServer::start(cfg).expect("start proxy");

    let payload = make_large_openai_payload(6);
    let orig_len = payload["messages"].as_array().unwrap().len();
    let started = Instant::now();
    let (status, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-slow",
        &payload,
    );
    let elapsed = started.elapsed();

    assert_eq!(status, 200);
    assert!(
        elapsed < Duration::from_millis(250),
        "proxy should fail-open near inline_wait_ms, took {elapsed:?}"
    );
    assert_eq!(handle.stats().inline_wait_timeouts, 1);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 1);
    let fwd: Value = serde_json::from_slice(&recorded[0].body).unwrap();
    assert_eq!(fwd["messages"].as_array().unwrap().len(), orig_len);

    handle.shutdown();
}

#[test]
fn proxy_overflow_400_retries_once_with_deterministic_fallback() {
    let dir = TempDir::new().expect("tempdir");
    let log_path = dir.path().join("overflow.jsonl");
    let attempt_counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&attempt_counter);

    let upstream = MockUpstream::start(move |_req, stream| {
        let attempt = counter_clone.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            let err = r#"{"error":{"type":"invalid_request_error","message":"This model's maximum context length is 8192 tokens: context_length_exceeded"}}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err.len(),
                err
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        } else {
            let ok = r#"{"id":"retry-ok"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ok.len(),
                ok
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    // Set threshold high so initial request passes straight through and triggers upstream 400.
    cfg.threshold_tokens = 1_000_000;
    cfg.target_tokens = 200;
    cfg.telemetry = Some(Arc::new(TelemetrySink::new(
        &log_path,
        "agent-compaction/v1",
    )));

    let handle = ProxyServer::start(cfg).expect("start proxy");

    let payload = make_large_openai_payload(14);
    let orig_len = payload["messages"].as_array().unwrap().len();
    let (status, _, body) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-ovf",
        &payload,
    );

    assert_eq!(status, 200);
    assert_eq!(String::from_utf8_lossy(&body), r#"{"id":"retry-ok"}"#);
    assert_eq!(handle.stats().overflow_retries, 1);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);
    let retry_payload: Value = serde_json::from_slice(&recorded[1].body).unwrap();
    assert!(retry_payload["messages"].as_array().unwrap().len() < orig_len);

    // Telemetry records overflow trigger + fallback outcome.
    let log_raw = fs::read_to_string(&log_path).expect("read overflow log");
    let event: CompactionTelemetryEvent =
        serde_json::from_str(log_raw.lines().next().expect("line")).expect("parse event");
    assert_eq!(event.schema, "agent-compaction/v1");
    assert_eq!(event.trigger.as_str(), "overflow");
    assert_eq!(event.outcome.as_str(), "fallback");

    handle.shutdown();
}

fn make_sized_openai_payload(model: &str, turns: usize, repeat_per_turn: usize) -> Value {
    let mut messages = vec![json!({"role": "system", "content": "You are a helpful assistant."})];
    for idx in 0..turns {
        let role = if idx % 2 == 0 { "user" } else { "assistant" };
        let filler = format!(
            "turn-{idx} {}",
            "alpha beta gamma delta ".repeat(repeat_per_turn)
        );
        messages.push(json!({"role": role, "content": filler}));
    }
    json!({
        "model": model,
        "messages": messages,
        "temperature": 0.2
    })
}

#[test]
fn proxy_per_model_context_window_triggers_proactive_compaction() {
    let upstream = MockUpstream::start(|_req, stream| {
        let ok = r#"{"ok":true}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ok.len(),
            ok
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 200_000;
    cfg.target_tokens = 120_000;
    cfg.model_context_windows = agent_compaction::cli::parse_model_context_windows(
        Some("claude-200k-test=200000"),
        &["qwen4-35b-a3b-abliterated=65536".to_owned()],
    )
    .expect("parse model context windows");
    let handle = ProxyServer::start(cfg).expect("start proxy");

    // ~52K estimated tokens: above 72% of 65,536 (47,185), well below 200K.
    let small_model_payload = make_sized_openai_payload("qwen4-35b-a3b-abliterated", 20, 440);
    let small_orig_bytes = serde_json::to_vec(&small_model_payload).unwrap().len();
    let (status1, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-qwen",
        &small_model_payload,
    );
    assert_eq!(status1, 200);

    // Same size payload for a 200K model must pass through untouched.
    let large_model_payload = make_sized_openai_payload("claude-200k-test", 20, 440);
    let large_orig_len = large_model_payload["messages"].as_array().unwrap().len();
    let large_orig_bytes = serde_json::to_vec(&large_model_payload).unwrap().len();
    let (status2, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-200k",
        &large_model_payload,
    );
    assert_eq!(status2, 200);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);
    let fwd_large: Value = serde_json::from_slice(&recorded[1].body).unwrap();
    assert!(
        recorded[0].body.len() < small_orig_bytes,
        "expected proactive compaction to shrink payload for 65536-window model ({} vs {})",
        recorded[0].body.len(),
        small_orig_bytes
    );
    assert_eq!(
        fwd_large["messages"].as_array().unwrap().len(),
        large_orig_len,
        "expected 200K model to remain untouched"
    );
    assert_eq!(
        recorded[1].body.len(),
        large_orig_bytes,
        "expected 200K model payload bytes to remain untouched"
    );

    let stats = handle.stats();
    assert_eq!(stats.compactions_triggered, 1);
    assert_eq!(stats.compactions_applied, 1);

    handle.shutdown();
}

#[test]
fn proxy_http_500_overflow_learns_window_and_scales_retry_target() {
    let attempt_counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&attempt_counter);

    let upstream = MockUpstream::start(move |_req, stream| {
        let attempt = counter_clone.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            let err = r#"{"error":{"message":"request exceeds the context window: prompt (79021 tokens) leaves no room to answer in the context (65536); requests are never truncated"}}"#;
            let resp = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err.len(),
                err
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        } else {
            let ok = r#"{"id":"retry-ok"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ok.len(),
                ok
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 200_000;
    cfg.target_tokens = 120_000;
    let handle = ProxyServer::start(cfg).expect("start proxy");

    // First request: ~52K estimated tokens (< 200K), hits HTTP 500 reporting prompt=79021, context=65536.
    // Should reactively compact with scaled target, retry successfully, AND learn 65536.
    let req1 = make_sized_openai_payload("local/qwen4-35b-a3b-abliterated", 20, 440);
    let orig_len = req1["messages"].as_array().unwrap().len();
    let req1_orig_bytes = serde_json::to_vec(&req1).unwrap().len();
    let (status1, _, body1) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-learn-1",
        &req1,
    );
    assert_eq!(status1, 200);
    assert_eq!(String::from_utf8_lossy(&body1), r#"{"id":"retry-ok"}"#);
    assert_eq!(handle.stats().overflow_retries, 1);

    // Second request (new session, same model): ~52K estimated tokens (> 72% of learned 65,536).
    // Should compact proactively without hitting upstream 500.
    let req2 = make_sized_openai_payload("qwen4-35b-a3b-abliterated", 20, 440);
    let req2_orig_bytes = serde_json::to_vec(&req2).unwrap().len();
    let (status2, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-learn-2",
        &req2,
    );
    assert_eq!(status2, 200);

    let recorded = upstream.requests();
    assert_eq!(
        recorded.len(),
        3,
        "expected initial + retry + proactive request"
    );

    let retry_payload: Value = serde_json::from_slice(&recorded[1].body).unwrap();
    let retry_msgs = retry_payload["messages"].as_array().unwrap();
    assert!(retry_msgs.len() < orig_len);
    // Target scaled by current_tokens / 79021 must shrink the retry significantly below half the original size.
    assert!(
        recorded[1].body.len() < req1_orig_bytes / 2,
        "expected aggressive scaled retry compaction ({} vs {} bytes, {} of {} messages)",
        recorded[1].body.len(),
        req1_orig_bytes,
        retry_msgs.len(),
        orig_len
    );

    assert!(
        recorded[2].body.len() < req2_orig_bytes,
        "expected learned 65536 window to trigger proactive compaction on next request ({} vs {} bytes)",
        recorded[2].body.len(),
        req2_orig_bytes
    );

    let stats = handle.stats();
    assert_eq!(stats.overflow_retries, 1);
    assert_eq!(stats.compactions_triggered, 1);
    assert_eq!(stats.compactions_applied, 1);

    handle.shutdown();
}

#[test]
fn proxy_ignores_non_token_400_errors_without_retrying_or_poisoning_window() {
    let err_body =
        r#"{"error":{"message":"tools.0.description exceeds the maximum of 2048 characters"}}"#;
    let upstream = MockUpstream::start(move |_req, stream| {
        let resp = format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            err_body.len(),
            err_body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 200_000;
    cfg.target_tokens = 120_000;
    let handle = ProxyServer::start(cfg).expect("start proxy");

    // First request hits non-token 400. Must return 400 directly with zero retries.
    let req1 = make_sized_openai_payload("tool-schema-model", 10, 120);
    let (status1, _, body1) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-nontoken-1",
        &req1,
    );
    assert_eq!(status1, 400);
    assert_eq!(String::from_utf8_lossy(&body1), err_body);
    assert_eq!(handle.stats().overflow_retries, 0);

    // Second request must NOT be proactively compacted (2048 was not learned as context window).
    let req2 = make_sized_openai_payload("tool-schema-model", 10, 120);
    let req2_orig_bytes = serde_json::to_vec(&req2).unwrap().len();
    let (status2, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-nontoken-2",
        &req2,
    );
    assert_eq!(status2, 400);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2, "expected no reactive overflow retries");
    assert_eq!(recorded[1].body.len(), req2_orig_bytes);
    assert_eq!(handle.stats().compactions_triggered, 0);
    assert_eq!(handle.stats().overflow_retries, 0);

    handle.shutdown();
}

#[test]
fn proxy_floor_guard_prevents_shrinking_window_below_succeeded_prompt() {
    let attempt_counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&attempt_counter);

    let upstream = MockUpstream::start(move |_req, stream| {
        let attempt = counter_clone.fetch_add(1, Ordering::SeqCst);
        if attempt == 1 {
            // Bogus overflow error claiming a 4,096-token context window after a ~20K request succeeded.
            let err = r#"{"error":{"message":"This model's maximum context length is 4096 tokens. However, your messages resulted in 20500 tokens."}}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err.len(),
                err
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        } else {
            let ok = r#"{"id":"ok"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ok.len(),
                ok
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 200_000;
    cfg.target_tokens = 120_000;
    let handle = ProxyServer::start(cfg).expect("start proxy");

    // 1. First request (~24K estimated tokens) succeeds, recording the floor.
    let req1 = make_sized_openai_payload("floor-test-model", 10, 400);
    let (status1, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-floor-1",
        &req1,
    );
    assert_eq!(status1, 200);

    // 2. Second request triggers bogus 4096-token overflow; retry runs, but 4096 must NOT be learned.
    let req2 = make_sized_openai_payload("floor-test-model", 10, 400);
    let (status2, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-floor-2",
        &req2,
    );
    assert_eq!(status2, 200);
    assert_eq!(handle.stats().overflow_retries, 1);

    // 3. Third request (~24K tokens, well above 72% of 4096 = 2949) must NOT be proactively compacted.
    let req3 = make_sized_openai_payload("floor-test-model", 10, 400);
    let req3_orig_bytes = serde_json::to_vec(&req3).unwrap().len();
    let (status3, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-floor-3",
        &req3,
    );
    assert_eq!(status3, 200);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 4, "expected ok + err + retry + ok");
    assert_eq!(recorded[3].body.len(), req3_orig_bytes);
    assert_eq!(handle.stats().compactions_triggered, 0);

    handle.shutdown();
}

#[test]
fn proxy_inline_wait_timeout_above_context_window_uses_deterministic_fallback() {
    let upstream = MockUpstream::start(|_req, stream| {
        let body = r#"{"ok":true}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 100;
    cfg.target_tokens = 250;
    cfg.inline_wait_ms = 40;
    // Set the configured window well below the ~3K estimated tokens of the payload.
    cfg.model_context_windows
        .insert("gpt-test".to_owned(), 1_024);
    cfg.strategy_factory = Some(Arc::new(|| {
        Box::new(SlowStrategy {
            delay: Duration::from_millis(350),
        })
    }));

    let handle = ProxyServer::start(cfg).expect("start proxy");

    let payload = make_large_openai_payload(14);
    let orig_len = payload["messages"].as_array().unwrap().len();
    let orig_bytes = serde_json::to_vec(&payload).unwrap().len();
    let started = Instant::now();
    let (status, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-window-timeout",
        &payload,
    );
    let elapsed = started.elapsed();

    assert_eq!(status, 200);
    assert!(
        elapsed < Duration::from_millis(250),
        "sync deterministic fallback should finish fast after inline_wait_ms, took {elapsed:?}"
    );

    let stats = handle.stats();
    assert_eq!(stats.inline_wait_timeouts, 1);
    assert_eq!(stats.inline_wait_fallback_compactions, 1);
    assert_eq!(stats.compactions_triggered, 1);
    assert_eq!(stats.compactions_applied, 1);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 1);
    let fwd: Value = serde_json::from_slice(&recorded[0].body).unwrap();
    assert!(
        fwd["messages"].as_array().unwrap().len() < orig_len,
        "expected deterministic fallback to reduce message count"
    );
    assert!(recorded[0].body.len() < orig_bytes);

    handle.shutdown();
}

#[test]
fn proxy_overflow_retry_timeout_uses_sync_deterministic_fallback() {
    let dir = TempDir::new().expect("tempdir");
    let pre_dir = dir.path().join("hooks.d").join("pre-compact");
    fs::create_dir_all(&pre_dir).unwrap();
    // Slow hook causes run_compaction_bounded (which discovers hooks) to exceed inline_wait_ms.
    let slow_hook = pre_dir.join("10-slow.sh");
    write_executable_script(
        &slow_hook,
        "#!/usr/bin/env sh\ncat >/dev/null\nsleep 0.4\necho '{\"decision\":\"allow\"}'\n",
    );

    let attempt_counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&attempt_counter);
    let upstream = MockUpstream::start(move |_req, stream| {
        let attempt = counter_clone.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            let err = r#"{"error":{"type":"invalid_request_error","message":"This model's maximum context length is 4096 tokens: context_length_exceeded"}}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err.len(),
                err
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        } else {
            let ok = r#"{"id":"retry-sync-ok"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ok.len(),
                ok
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 1_000_000;
    cfg.target_tokens = 200;
    cfg.inline_wait_ms = 50;
    cfg.hook_discovery = HookDiscoveryConfig::default().with_config_dir(dir.path());

    let handle = ProxyServer::start(cfg).expect("start proxy");

    let payload = make_large_openai_payload(14);
    let orig_len = payload["messages"].as_array().unwrap().len();
    let (status, _, body) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-ovf-timeout",
        &payload,
    );

    assert_eq!(status, 200);
    assert_eq!(String::from_utf8_lossy(&body), r#"{"id":"retry-sync-ok"}"#);

    let stats = handle.stats();
    assert_eq!(stats.overflow_retries, 1);
    assert_eq!(stats.inline_wait_timeouts, 1);
    assert_eq!(stats.inline_wait_fallback_compactions, 1);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);
    let retry_payload: Value = serde_json::from_slice(&recorded[1].body).unwrap();
    assert!(retry_payload["messages"].as_array().unwrap().len() < orig_len);

    handle.shutdown();
}

#[test]
fn proxy_overflow_only_mode_skips_proactive_rewriting_and_recovers_on_overflow() {
    let attempt_counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&attempt_counter);
    let upstream = MockUpstream::start(move |_req, stream| {
        let attempt = counter_clone.fetch_add(1, Ordering::SeqCst);
        if attempt == 1 {
            let err = r#"{"error":{"type":"invalid_request_error","message":"This model's maximum context length is 4096 tokens: context_length_exceeded"}}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err.len(),
                err
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        } else {
            let ok = r#"{"ok":true}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ok.len(),
                ok
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.mode = ProxyMode::OverflowOnly;
    cfg.threshold_tokens = 100;
    cfg.target_tokens = 200;
    let handle = ProxyServer::start(cfg).expect("start proxy");

    // Turn 1: above threshold, must still be forwarded byte-for-byte unchanged.
    let turn1 = make_large_openai_payload(14);
    let turn1_bytes = serde_json::to_vec(&turn1).unwrap();
    let (status1, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-ovf-only",
        &turn1,
    );
    assert_eq!(status1, 200);

    // Turn 2: upstream returns 400 overflow -> proxy retries deterministically and succeeds.
    let mut turn2 = turn1.clone();
    turn2["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role": "user", "content": "trigger overflow"}));
    let turn2_orig_len = turn2["messages"].as_array().unwrap().len();
    let (status2, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-ovf-only",
        &turn2,
    );
    assert_eq!(status2, 200);

    // Turn 3: must NOT hit prefix_cache from turn 2's overflow recovery.
    let mut turn3 = turn2.clone();
    turn3["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role": "assistant", "content": "after overflow"}));
    let turn3_bytes = serde_json::to_vec(&turn3).unwrap();
    let (status3, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-ovf-only",
        &turn3,
    );
    assert_eq!(status3, 200);

    let stats = handle.stats();
    assert_eq!(stats.compactions_triggered, 0);
    assert_eq!(stats.compactions_applied, 0);
    assert_eq!(stats.prefix_cache_hits, 0);
    assert_eq!(stats.overflow_retries, 1);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 4, "expected turn1 + turn2 + retry + turn3");
    assert_eq!(recorded[0].body, turn1_bytes);
    let retry_payload: Value = serde_json::from_slice(&recorded[2].body).unwrap();
    assert!(retry_payload["messages"].as_array().unwrap().len() < turn2_orig_len);
    assert_eq!(recorded[3].body, turn3_bytes);

    handle.shutdown();
}

#[test]
fn proxy_overflow_only_preserves_bytes_with_every_turn_pins_and_proactive_injects() {
    use agent_compaction::pinned_context::{
        PinnedContextActor, PinnedContextInjectMode, PinnedContextKind, PinnedContextScope,
        PinnedContextStore, PinnedContextUpsert,
    };
    use agent_compaction::reload::StateStore;

    let tmp = tempfile::tempdir().unwrap();
    let pin_marker = "ALWAYS_KEEP_THIS_PIN_MARKER";
    let pin_store = PinnedContextStore::new(tmp.path());
    pin_store
        .upsert(PinnedContextUpsert {
            key: "rule.cache".to_owned(),
            scope: PinnedContextScope::Global,
            kind: PinnedContextKind::Directive,
            content: Some(pin_marker.to_owned()),
            inject_mode: PinnedContextInjectMode::EveryTurn,
            priority: 50,
            actor: PinnedContextActor::User,
            ..Default::default()
        })
        .unwrap();

    // Upstream returns 400 overflow on attempt 1 (OverflowOnly turn 2), 200 otherwise.
    let attempt_counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&attempt_counter);
    let upstream = MockUpstream::start(move |_req, stream| {
        let attempt = counter_clone.fetch_add(1, Ordering::SeqCst);
        let (status, body) = if attempt == 1 {
            (
                "400 Bad Request",
                r#"{"error":{"type":"invalid_request_error","message":"This model's maximum context length is 4096 tokens: context_length_exceeded"}}"#,
            )
        } else {
            ("200 OK", r#"{"ok":true}"#)
        };
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    // 1. OverflowOnly: normal turn must stay byte-for-byte untouched; overflow retry injects pin.
    let mut ovf_cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    ovf_cfg.mode = ProxyMode::OverflowOnly;
    ovf_cfg.state_store = Some(StateStore::new(tmp.path()));
    ovf_cfg.threshold_tokens = 100;
    ovf_cfg.target_tokens = 200;
    let ovf_handle = ProxyServer::start(ovf_cfg).expect("start overflow-only proxy");

    let payload = make_large_openai_payload(12);
    let payload_bytes = serde_json::to_vec(&payload).unwrap();
    let (s1, _, _) = send_post_json(
        ovf_handle.local_addr(),
        "/v1/chat/completions",
        "sess-ovf-pin",
        &payload,
    );
    assert_eq!(s1, 200);

    let (s2, _, _) = send_post_json(
        ovf_handle.local_addr(),
        "/v1/chat/completions",
        "sess-ovf-pin",
        &payload,
    );
    assert_eq!(s2, 200);
    ovf_handle.shutdown();

    let ovf_recorded = upstream.requests();
    assert_eq!(ovf_recorded.len(), 3, "normal + overflow + retry");
    assert_eq!(
        ovf_recorded[0].body, payload_bytes,
        "OverflowOnly normal turn must remain byte-for-byte untouched"
    );
    assert!(
        !String::from_utf8_lossy(&ovf_recorded[0].body).contains(pin_marker),
        "OverflowOnly normal turn must NOT inject EveryTurn pinned context"
    );
    assert!(
        String::from_utf8_lossy(&ovf_recorded[2].body).contains(pin_marker),
        "OverflowOnly overflow recovery retry MUST inject pinned context"
    );

    // 2. Proactive: normal turn MUST inject EveryTurn pinned context.
    let mut pro_cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    pro_cfg.mode = ProxyMode::Proactive;
    pro_cfg.state_store = Some(StateStore::new(tmp.path()));
    pro_cfg.threshold_tokens = 100_000;
    pro_cfg.target_tokens = 60_000;
    let pro_handle = ProxyServer::start(pro_cfg).expect("start proactive proxy");

    let small_payload = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello proactive"}]
    });
    let (sp, _, _) = send_post_json(
        pro_handle.local_addr(),
        "/v1/chat/completions",
        "sess-pro-pin",
        &small_payload,
    );
    assert_eq!(sp, 200);
    pro_handle.shutdown();

    let all_recorded = upstream.requests();
    assert_eq!(all_recorded.len(), 4);
    assert!(
        String::from_utf8_lossy(&all_recorded[3].body).contains(pin_marker),
        "Proactive mode normal turn MUST inject EveryTurn pinned context"
    );
}

#[test]
fn proxy_passthrough_mode_forwards_untouched_without_retry() {
    let err_body = r#"{"error":{"type":"invalid_request_error","message":"This model's maximum context length is 4096 tokens: context_length_exceeded"}}"#;
    let upstream = MockUpstream::start(move |_req, stream| {
        let resp = format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            err_body.len(),
            err_body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.mode = ProxyMode::Passthrough;
    cfg.threshold_tokens = 100;
    cfg.target_tokens = 50;
    let handle = ProxyServer::start(cfg).expect("start proxy");

    let payload = make_large_openai_payload(14);
    let payload_bytes = serde_json::to_vec(&payload).unwrap();
    let (status, _, body) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-passthrough",
        &payload,
    );

    assert_eq!(status, 400);
    assert_eq!(String::from_utf8_lossy(&body), err_body);

    let stats = handle.stats();
    assert_eq!(stats.compactions_triggered, 0);
    assert_eq!(stats.compactions_applied, 0);
    assert_eq!(stats.prefix_cache_hits, 0);
    assert_eq!(stats.overflow_retries, 0);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].body, payload_bytes);

    handle.shutdown();
}

#[test]
fn proxy_overflow_preserves_latest_user_message_when_overhead_exceeds_target() {
    let attempt_counter = Arc::new(AtomicUsize::new(0));
    let counter_clone = Arc::clone(&attempt_counter);
    let upstream = MockUpstream::start(move |_req, stream| {
        let attempt = counter_clone.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            let err = r#"{"error":{"type":"invalid_request_error","message":"This model's maximum context length is 4096 tokens: context_length_exceeded"}}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err.len(),
                err
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        } else {
            let ok = r#"{"id":"retry-non-empty"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ok.len(),
                ok
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 1_000_000;
    cfg.target_tokens = 100;
    let handle = ProxyServer::start(cfg).expect("start proxy");

    let payload = json!({
        "model": "gpt-test",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "big_tool",
                    "description": "schema ".repeat(500),
                    "parameters": {"type": "object", "properties": {}}
                }
            }
        ],
        "messages": [
            {"role": "user", "content": "old turn one ".repeat(30)},
            {"role": "assistant", "content": "old reply ".repeat(30)},
            {"role": "user", "content": "keep latest user turn"}
        ]
    });

    let (status, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-overhead",
        &payload,
    );
    assert_eq!(status, 200);
    assert_eq!(handle.stats().overflow_retries, 1);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);
    let retry_payload: Value = serde_json::from_slice(&recorded[1].body).unwrap();
    let retry_msgs = retry_payload["messages"].as_array().unwrap();
    assert!(
        !retry_msgs.is_empty(),
        "retry payload must never send empty messages array"
    );
    assert!(
        retry_msgs
            .iter()
            .any(|m| m["content"].as_str() == Some("keep latest user turn"))
    );

    handle.shutdown();
}

#[test]
fn proxy_inbox_profile_with_large_overhead_preserves_latest_user_turn() {
    let dir = TempDir::new().expect("tempdir");
    let post_dir = dir.path().join("hooks.d").join("post-compact");
    let post_hook = post_dir.join("10-rehydrate.sh");
    write_executable_script(
        &post_hook,
        "#!/usr/bin/env sh\ncat >/dev/null\necho '{\"rehydrate_blocks\":[{\"id\":\"post-state\",\"role\":\"user\",\"text\":\"rehydrated-state-block\"}]}'\n",
    );

    let upstream = MockUpstream::start(|_req, stream| {
        let ok = r#"{"ok":true}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ok.len(),
            ok
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.profile = Some(CompactionProfile::resolve("inbox").expect("inbox profile"));
    cfg.hook_discovery = HookDiscoveryConfig::default().with_config_dir(dir.path());
    cfg.threshold_tokens = 1_000;
    cfg.target_tokens = 24_000;
    let handle = ProxyServer::start(cfg).expect("start proxy");

    // Create >24K tokens of tool schema overhead so effective_target is clamped to 1.
    let turn1 = json!({
        "model": "gpt-test",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "huge_tool",
                    "description": "schema token filler ".repeat(5_500),
                    "parameters": {"type": "object", "properties": {}}
                }
            }
        ],
        "messages": [
            {"role": "user", "content": "old user turn ".repeat(40)},
            {"role": "assistant", "content": "old assistant reply ".repeat(40)},
            {"role": "user", "content": "latest user turn must survive"}
        ]
    });

    let (status1, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-inbox-overhead",
        &turn1,
    );
    assert_eq!(status1, 200);
    assert!(
        handle.stats().compactions_triggered >= 1,
        "expected Turn 1 to trigger compaction"
    );

    // Turn 2 extends Turn 1 with a new user turn: must NOT splice a wiped role_contract/rehydrate-only prefix.
    let mut turn2 = turn1.clone();
    let msgs2_mut = turn2["messages"].as_array_mut().unwrap();
    msgs2_mut.push(json!({"role": "assistant", "content": "follow-up reply"}));
    msgs2_mut.push(json!({"role": "user", "content": "latest user turn 2"}));
    let (status2, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-inbox-overhead",
        &turn2,
    );
    assert_eq!(status2, 200);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);

    let fwd1: Value = serde_json::from_slice(&recorded[0].body).unwrap();
    let msgs1 = fwd1["messages"].as_array().unwrap();
    assert!(
        msgs1
            .iter()
            .any(|m| m["content"].as_str() == Some("latest user turn must survive")),
        "Turn 1 must preserve latest user turn, got: {msgs1:?}"
    );

    let fwd2: Value = serde_json::from_slice(&recorded[1].body).unwrap();
    let msgs2 = fwd2["messages"].as_array().unwrap();
    assert!(
        msgs2
            .iter()
            .any(|m| m["content"].as_str() == Some("latest user turn 2")),
        "Turn 2 must preserve its latest user turn rather than only role_contract/rehydrated blocks, got: {msgs2:?}"
    );

    handle.shutdown();
}

struct WipingStrategy;

impl CompactionStrategy for WipingStrategy {
    fn compact(&self, _plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
        Ok(StrategyOutput {
            messages: vec![
                json!({"role": "system", "content": "<!-- role-contract:inbox -->\nPinned contract"}),
                json!({"role": "system", "content": "rehydrated", "rehydrated": true}),
            ],
            tokens_after: 1,
            compacted_summary: None,
        })
    }
}

#[test]
fn proxy_wipe_guard_rejects_synthetic_and_rehydrated_only_output() {
    let upstream = MockUpstream::start(|_req, stream| {
        let ok = r#"{"ok":true}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ok.len(),
            ok
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 10;
    cfg.target_tokens = 5;
    cfg.strategy_factory = Some(Arc::new(|| Box::new(WipingStrategy)));
    let handle = ProxyServer::start(cfg).expect("start proxy");

    let turn1 = json!({
        "model": "gpt-test",
        "messages": [
            {"role": "user", "content": "first real user message ".repeat(20)},
            {"role": "assistant", "content": "first real assistant reply ".repeat(20)},
            {"role": "user", "content": "second real user message"}
        ]
    });
    let orig_msgs1 = turn1["messages"].as_array().unwrap().clone();

    let (status1, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-wipe-guard",
        &turn1,
    );
    assert_eq!(status1, 200);
    assert_eq!(handle.stats().compactions_triggered, 1);

    let mut turn2 = turn1.clone();
    turn2["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role": "assistant", "content": "follow-up assistant"}));
    let orig_msgs2 = turn2["messages"].as_array().unwrap().clone();

    let (status2, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-wipe-guard",
        &turn2,
    );
    assert_eq!(status2, 200);

    let stats = handle.stats();
    assert_eq!(
        stats.prefix_cache_hits, 0,
        "wiped output must never be inserted into prefix_cache"
    );

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);

    let fwd1: Value = serde_json::from_slice(&recorded[0].body).unwrap();
    assert_eq!(
        fwd1["messages"].as_array().unwrap(),
        &orig_msgs1,
        "Turn 1 must reject wiped output and forward original messages unchanged"
    );

    let fwd2: Value = serde_json::from_slice(&recorded[1].body).unwrap();
    assert_eq!(
        fwd2["messages"].as_array().unwrap(),
        &orig_msgs2,
        "Turn 2 must reject wiped output and forward original messages unchanged"
    );

    handle.shutdown();
}
