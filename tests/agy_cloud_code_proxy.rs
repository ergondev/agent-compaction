use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use serde_json::{Value, json};

use agent_compaction::hooks::HookDiscoveryConfig;
use agent_compaction::proxy::{ProxyConfig, ProxyMode, ProxyServer, UpstreamUrl};

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    target: String,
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
                    if let Some(req) = read_simple_http_request(&mut stream) {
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
        if let Some((k, v)) = t.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).ok()?;
    }

    Some(RecordedRequest {
        method,
        target,
        body,
    })
}

fn send_post_json(addr: SocketAddr, target: &str, body: &Value) -> (u16, String, Vec<u8>) {
    let payload = serde_json::to_vec(body).expect("serialize request JSON");
    let raw = format!(
        "POST {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let mut stream = TcpStream::connect(addr).expect("connect proxy");
    stream.write_all(raw.as_bytes()).expect("write headers");
    stream.write_all(&payload).expect("write body");
    stream.flush().expect("flush request");

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).expect("read status");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("u16 status");

    let mut content_type = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).expect("read header");
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-type")
        {
            content_type = v.trim().to_owned();
        }
    }

    let mut resp_body = Vec::new();
    reader.read_to_end(&mut resp_body).expect("read body");
    (status, content_type, resp_body)
}

fn write_json_response(stream: &mut TcpStream, status: u16, reason: &str, body: &Value) {
    let bytes = serde_json::to_vec(body).expect("serialize response");
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.write_all(&bytes);
    let _ = stream.flush();
}

fn write_sse_response(stream: &mut TcpStream, sse_body: &str) {
    let bytes = sse_body.as_bytes();
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.write_all(bytes);
    let _ = stream.flush();
}

fn build_large_cloud_code_contents(extra_turns: usize) -> Vec<Value> {
    let filler = "Verbose build output line for compaction testing. ".repeat(20);
    let mut contents = vec![json!({
        "role": "user",
        "parts": [{ "text": "Start debugging the failing service." }]
    })];

    for i in 0..extra_turns {
        contents.push(json!({
            "role": "model",
            "parts": [{ "text": format!("Observation {i}: {filler}") }]
        }));
        contents.push(json!({
            "role": "user",
            "parts": [{ "text": format!("Follow-up {i}: please continue checking {filler}") }]
        }));
    }

    // Place a signed thought + functionCall/functionResponse pair in the recent tail
    // so proactive compaction retains it intact.
    contents.push(json!({
        "role": "model",
        "parts": [
            {
                "thought": true,
                "text": "Plan: inspect logs and configuration first.",
                "thoughtSignature": "sig-thought-1"
            },
            {
                "functionCall": {
                    "id": "call-init",
                    "name": "read_file",
                    "args": { "path": "Cargo.toml" }
                },
                "thoughtSignature": "sig-fn-1"
            }
        ]
    }));
    contents.push(json!({
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "id": "call-init",
                    "name": "read_file",
                    "response": { "output": "package name = agent-compaction" }
                }
            }
        ]
    }));
    contents.push(json!({
        "role": "user",
        "parts": [{ "text": "Summarize the root cause and next fix." }]
    }));
    contents
}

fn cloud_code_envelope(session_id: &str, contents: Vec<Value>) -> Value {
    json!({
        "model": "gemini-4-neon",
        "project": "test-proj",
        "request": {
            "session_id": session_id,
            "systemInstruction": {
                "parts": [{ "text": "You are a helpful software engineer." }]
            },
            "tools": [
                {
                    "functionDeclarations": [
                        { "name": "read_file", "description": "Read a workspace file" }
                    ]
                }
            ],
            "contents": contents
        }
    })
}

fn count_tool_ids(contents: &[Value], key: &str) -> Vec<String> {
    let mut ids = Vec::new();
    for msg in contents {
        if let Some(parts) = msg.get("parts").and_then(Value::as_array) {
            for part in parts {
                if let Some(id) = part
                    .get(key)
                    .and_then(|v| v.get("id"))
                    .and_then(Value::as_str)
                {
                    ids.push(id.to_owned());
                }
            }
        }
    }
    ids.sort();
    ids
}

#[test]
fn non_generation_cloud_code_endpoints_pass_through_untouched() {
    let upstream = MockUpstream::start(|req, stream| {
        if req.target.contains("loadCodeAssist") {
            write_json_response(
                stream,
                200,
                "OK",
                &json!({ "cloudaicompanionProject": "test-proj" }),
            );
        } else {
            write_json_response(stream, 200, "OK", &json!({ "totalTokens": 9999 }));
        }
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.mode = ProxyMode::Proactive;
    cfg.threshold_tokens = 100;
    cfg.target_tokens = 50;
    cfg.threshold_tokens_explicit = true;
    cfg.target_tokens_explicit = true;
    cfg.hook_discovery = HookDiscoveryConfig::disabled();

    let proxy = ProxyServer::start(cfg).expect("start proxy");

    let load_body = json!({ "metadata": { "ideType": "IDE_UNSPECIFIED" } });
    let (status, _, _) =
        send_post_json(proxy.local_addr(), "/v1internal:loadCodeAssist", &load_body);
    assert_eq!(status, 200);

    let count_body = cloud_code_envelope("agy-count-sess", build_large_cloud_code_contents(10));
    let (status, _, _) = send_post_json(proxy.local_addr(), "/v1internal:countTokens", &count_body);
    assert_eq!(status, 200);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].method, "POST");
    assert_eq!(recorded[0].target, "/v1internal:loadCodeAssist");
    assert_eq!(
        serde_json::from_slice::<Value>(&recorded[0].body).unwrap(),
        load_body
    );

    assert_eq!(recorded[1].target, "/v1internal:countTokens");
    assert_eq!(
        serde_json::from_slice::<Value>(&recorded[1].body).unwrap(),
        count_body
    );

    let stats = proxy.stats();
    assert_eq!(stats.compactions_triggered, 0);
    assert_eq!(stats.compactions_applied, 0);
    assert_eq!(stats.prefix_cache_hits, 0);
}

#[test]
fn stream_generate_content_proactively_compacts_preserves_envelope_and_hits_prefix_cache() {
    let sse_payload = "data: {\"response\":{\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Found it.\"}]}}]}}\n\n";
    let upstream = MockUpstream::start(move |_req, stream| {
        write_sse_response(stream, sse_payload);
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.mode = ProxyMode::Proactive;
    cfg.threshold_tokens = 1_200;
    cfg.target_tokens = 600;
    cfg.threshold_tokens_explicit = true;
    cfg.target_tokens_explicit = true;
    cfg.hook_discovery = HookDiscoveryConfig::disabled();

    let proxy = ProxyServer::start(cfg).expect("start proxy");

    let initial_contents = build_large_cloud_code_contents(12);
    let turn1 = cloud_code_envelope("agy-sess-1", initial_contents.clone());
    let raw_turn1_len = serde_json::to_vec(&turn1).unwrap().len();

    let (status1, ct1, resp1) = send_post_json(
        proxy.local_addr(),
        "/v1internal:streamGenerateContent?alt=sse",
        &turn1,
    );
    assert_eq!(status1, 200);
    assert!(ct1.contains("text/event-stream"), "got content-type: {ct1}");
    assert_eq!(String::from_utf8_lossy(&resp1), sse_payload);

    let stats1 = proxy.stats();
    assert_eq!(stats1.compactions_triggered, 1);
    assert_eq!(stats1.compactions_applied, 1);
    assert_eq!(stats1.prefix_cache_hits, 0);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 1);
    assert_eq!(
        recorded[0].target,
        "/v1internal:streamGenerateContent?alt=sse"
    );
    assert!(
        recorded[0].body.len() < raw_turn1_len,
        "expected compacted body ({}) < original ({raw_turn1_len})",
        recorded[0].body.len()
    );

    let forwarded: Value = serde_json::from_slice(&recorded[0].body).expect("forwarded JSON");
    assert_eq!(forwarded["model"], "gemini-4-neon");
    assert_eq!(forwarded["project"], "test-proj");
    assert_eq!(forwarded["request"]["session_id"], "agy-sess-1");
    assert_eq!(
        forwarded["request"]["systemInstruction"],
        turn1["request"]["systemInstruction"]
    );
    assert_eq!(forwarded["request"]["tools"], turn1["request"]["tools"]);

    let fwd_contents = forwarded["request"]["contents"]
        .as_array()
        .expect("forwarded contents");
    assert_eq!(
        count_tool_ids(fwd_contents, "functionCall"),
        count_tool_ids(fwd_contents, "functionResponse"),
        "functionCall/functionResponse pairing must stay balanced"
    );
    let fwd_text = serde_json::to_string(&forwarded).unwrap();
    assert!(
        fwd_text.contains("\"functionCall\""),
        "expected retained signed functionCall in forwarded contents"
    );
    assert!(
        fwd_text.contains("sig-fn-1"),
        "thoughtSignature on retained functionCall must survive"
    );
    assert!(
        fwd_text.contains("sig-thought-1"),
        "thoughtSignature on retained thought part must survive"
    );

    // Turn 2 extends the same conversation under `agy-sess-1` -> should hit PrefixCache.
    let mut turn2_contents = initial_contents;
    turn2_contents.push(json!({
        "role": "model",
        "parts": [{ "text": "Found it." }]
    }));
    turn2_contents.push(json!({
        "role": "user",
        "parts": [{ "text": "Apply the fix and verify." }]
    }));
    let turn2 = cloud_code_envelope("agy-sess-1", turn2_contents);

    let (status2, ct2, resp2) = send_post_json(
        proxy.local_addr(),
        "/v1internal:streamGenerateContent?alt=sse",
        &turn2,
    );
    assert_eq!(status2, 200);
    assert!(ct2.contains("text/event-stream"));
    assert_eq!(String::from_utf8_lossy(&resp2), sse_payload);

    let stats2 = proxy.stats();
    assert!(
        stats2.prefix_cache_hits > 0,
        "expected prefix cache hit on turn 2, got stats={stats2:?}"
    );
}

#[test]
fn stream_generate_content_retries_with_compacted_contents_on_400_overflow() {
    let attempt = Arc::new(AtomicUsize::new(0));
    let attempt_clone = Arc::clone(&attempt);
    let sse_ok = "data: {\"response\":{\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Recovered.\"}]}}]}}\n\n";

    let upstream = MockUpstream::start(move |_req, stream| {
        let n = attempt_clone.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &json!({
                    "error": {
                        "code": 400,
                        "message": "The input token count (250000) exceeds the maximum number of tokens allowed (200000).",
                        "status": "INVALID_ARGUMENT"
                    }
                }),
            );
        } else {
            write_sse_response(stream, sse_ok);
        }
    });

    // High proactive threshold so the first request hits upstream uncompacted.
    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.mode = ProxyMode::Proactive;
    cfg.threshold_tokens = 200_000;
    cfg.target_tokens = 1_000;
    cfg.threshold_tokens_explicit = true;
    cfg.target_tokens_explicit = true;
    cfg.hook_discovery = HookDiscoveryConfig::disabled();

    let proxy = ProxyServer::start(cfg).expect("start proxy");

    let req_body = cloud_code_envelope("agy-overflow-sess", build_large_cloud_code_contents(14));
    let (status, ct, body) = send_post_json(
        proxy.local_addr(),
        "/v1internal:streamGenerateContent?alt=sse",
        &req_body,
    );
    assert_eq!(status, 200);
    assert!(ct.contains("text/event-stream"), "got content-type: {ct}");
    assert_eq!(String::from_utf8_lossy(&body), sse_ok);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2, "expected initial attempt + 1 retry");
    assert!(
        recorded[1].body.len() < recorded[0].body.len(),
        "retry body ({}) must be smaller than initial ({})",
        recorded[1].body.len(),
        recorded[0].body.len()
    );

    let retry_json: Value = serde_json::from_slice(&recorded[1].body).expect("retry JSON");
    assert_eq!(retry_json["model"], "gemini-4-neon");
    assert_eq!(retry_json["project"], "test-proj");
    assert_eq!(retry_json["request"]["session_id"], "agy-overflow-sess");
    assert!(retry_json["request"]["contents"].is_array());

    let stats = proxy.stats();
    assert_eq!(stats.overflow_retries, 1);
}
