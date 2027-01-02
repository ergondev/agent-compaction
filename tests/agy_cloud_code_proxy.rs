use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use serde_json::{Value, json};

use agent_compaction::adapters::GeminiAdapter;
use agent_compaction::engine::{
    CompactionEngine, CompactionRequest, DeterministicOverflowFallback, WireAdapter,
};
use agent_compaction::hooks::{CompactionTrigger, HookDiscoveryConfig, HookRunner, ProviderKind};
use agent_compaction::profiles::{CompactionLevel, CompactionProfile, ReasoningPolicy};
use agent_compaction::proxy::{ProxyConfig, ProxyMode, ProxyServer, UpstreamUrl};
use agent_compaction::scoring::{
    HeuristicScorer, SalienceCompactionStrategy, SalienceConfig, SalienceScorer, ScoreRequest,
};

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

fn validate_gemini_function_response_schema(payload: &Value) -> Result<(), String> {
    let contents = payload
        .get("request")
        .and_then(|r| r.get("contents"))
        .or_else(|| payload.get("contents"))
        .and_then(Value::as_array)
        .ok_or_else(|| "missing contents array".to_owned())?;

    for (c_idx, content) in contents.iter().enumerate() {
        let Some(parts) = content.get("parts").and_then(Value::as_array) else {
            continue;
        };
        for (p_idx, part) in parts.iter().enumerate() {
            for fr_key in ["function_response", "functionResponse"] {
                if let Some(fr) = part.get(fr_key) {
                    if let Some(resp) = fr.get("response")
                        && !resp.is_object()
                    {
                        return Err(format!(
                            "request.contents[{c_idx}].parts[{p_idx}].{fr_key}.response must be an object, got {resp}"
                        ));
                    }
                    if let Some(fr_parts) = fr.get("parts") {
                        let arr = fr_parts.as_array().ok_or_else(|| {
                            format!(
                                "request.contents[{c_idx}].parts[{p_idx}].{fr_key}.parts must be an array"
                            )
                        })?;
                        if arr.is_empty() {
                            return Err(format!(
                                "request.contents[{c_idx}].parts[{p_idx}].{fr_key}.parts must be omitted when empty"
                            ));
                        }
                        for (fp_idx, fp) in arr.iter().enumerate() {
                            if fp.get("text").is_some() {
                                return Err(format!(
                                    "Invalid JSON payload received. Unknown name \"text\" at 'request.contents[{c_idx}].parts[{p_idx}].function_response.parts[{fp_idx}]': Cannot find field."
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Fixed-score scorer that places every candidate in the Abridge band so multimodal
/// function_response parts are deterministically abridged rather than kept verbatim or dropped.
struct FixedAbridgeScorer(f64);

impl SalienceScorer for FixedAbridgeScorer {
    fn score(
        &self,
        request: &ScoreRequest,
    ) -> Result<std::collections::HashMap<String, f64>, agent_compaction::engine::CompactionError>
    {
        Ok(request
            .candidates
            .iter()
            .map(|c| (c.id.clone(), self.0))
            .collect())
    }
}

fn build_multimodal_function_response_contents() -> Vec<Value> {
    let b64_blob = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB".repeat(128);
    let long_output = "Tool output detail line for compaction regression testing. ".repeat(30);
    vec![
        json!({
            "role": "user",
            "parts": [{ "text": "Inspect the screenshots and attachments." }]
        }),
        // Snake_case function_call + function_response with single inline_data part.
        json!({
            "role": "model",
            "parts": [{
                "function_call": {
                    "id": "call-snake-inline",
                    "name": "read_file",
                    "args": { "path": "shot1.png" }
                }
            }]
        }),
        json!({
            "role": "user",
            "parts": [{
                "function_response": {
                    "id": "call-snake-inline",
                    "name": "read_file",
                    "response": { "output": format!("Read shot1.png: {long_output}") },
                    "parts": [{
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": b64_blob
                        }
                    }]
                }
            }]
        }),
        // Snake_case function_call + function_response with file_data and a remaining non-media part.
        json!({
            "role": "model",
            "parts": [{
                "function_call": {
                    "id": "call-snake-mixed",
                    "name": "read_file",
                    "args": { "path": "clip.mp4" }
                }
            }]
        }),
        json!({
            "role": "user",
            "parts": [{
                "function_response": {
                    "id": "call-snake-mixed",
                    "name": "read_file",
                    "response": { "ok": true },
                    "parts": [
                        {
                            "file_data": {
                                "mime_type": "video/mp4",
                                "file_uri": "gs://bucket/clip.mp4"
                            }
                        },
                        {
                            "video_metadata": { "fps": 1 }
                        }
                    ]
                }
            }]
        }),
        // CamelCase functionCall + functionResponse with inlineData + fileData.
        json!({
            "role": "model",
            "parts": [{
                "functionCall": {
                    "id": "call-camel-media",
                    "name": "capture_screenshot",
                    "args": { "url": "https://example.com" }
                }
            }]
        }),
        json!({
            "role": "user",
            "parts": [{
                "functionResponse": {
                    "id": "call-camel-media",
                    "name": "capture_screenshot",
                    "response": { "result": format!("Captured page: {long_output}") },
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": b64_blob
                            }
                        },
                        {
                            "fileData": {
                                "mimeType": "application/pdf",
                                "fileUri": "https://generativelanguage.googleapis.com/v1beta/files/report"
                            }
                        }
                    ]
                }
            }]
        }),
        // Top-level model Content.parts[] with inlineData & inline_data plus a long descriptive
        // text part (not folded by short-narration folding; media parts must still become {"text": ...}).
        json!({
            "role": "model",
            "parts": [
                {
                    "text": format!("Rendered diagnostic charts for src/scoring/compress.rs: {long_output}")
                },
                {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": b64_blob
                    }
                },
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": b64_blob
                    }
                }
            ]
        }),
        // Mutating tool call + snake_case function_response with inline_data (tests DropResultOnly path).
        json!({
            "role": "model",
            "parts": [{
                "function_call": {
                    "id": "call-mut-1",
                    "name": "write_file",
                    "args": { "path": "out.png" }
                }
            }]
        }),
        json!({
            "role": "user",
            "parts": [{
                "function_response": {
                    "id": "call-mut-1",
                    "name": "write_file",
                    "response": { "output": "wrote out.png" },
                    "parts": [{
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": b64_blob
                        }
                    }]
                }
            }]
        }),
        // Recent tail anchor.
        json!({
            "role": "user",
            "parts": [{ "text": "Summarize what you observed in all screenshots." }]
        }),
    ]
}

#[test]
fn gemini_compaction_across_all_levels_and_modes_never_writes_text_into_function_response_parts() {
    let custom_aggressive = CompactionProfile {
        name: "aggressive-test".to_owned(),
        level: CompactionLevel::Aggressive,
        threshold_ratio: 0.55,
        target_ratio: 0.25,
        threshold_tokens_cap: Some(80_000),
        target_tokens_cap: Some(32_000),
        preserve_recent: 1,
        reasoning_policy: ReasoningPolicy::Abridge,
        role_contract: None,
        strip_chatter: true,
        supersede_keyed_state: true,
        protect_latest_state_blocks: true,
    };

    let mut worker = CompactionProfile::builtin("worker").unwrap();
    worker.preserve_recent = 1;
    let mut orchestrator = CompactionProfile::builtin("orchestrator").unwrap();
    orchestrator.preserve_recent = 1;
    let mut inbox = CompactionProfile::builtin("inbox").unwrap();
    inbox.preserve_recent = 1;

    let profiles: Vec<(&str, Option<CompactionProfile>)> = vec![
        ("default-none", None),
        ("light-worker", Some(worker)),
        ("balanced-orchestrator", Some(orchestrator)),
        ("aggressive-custom", Some(custom_aggressive)),
        ("razor-inbox", Some(inbox)),
    ];

    for (label, profile) in profiles {
        for (mode_label, score_val, target_tokens) in [
            ("abridge-band", 0.35, 100_000),
            ("low-score-drop-and-drop-result", 0.05, 100_000),
            ("budget-pressure", 0.80, 400),
        ] {
            let envelope = cloud_code_envelope(
                &format!("sess-{label}-{mode_label}"),
                build_multimodal_function_response_contents(),
            );
            let adapter = GeminiAdapter;
            let decoded = adapter.decode_payload(envelope).expect("decode gemini");

            let salience_cfg = profile
                .as_ref()
                .map(|p| {
                    let mut cfg = p.salience_config();
                    cfg.preserve_recent = 1;
                    cfg
                })
                .unwrap_or(SalienceConfig {
                    preserve_recent: 1,
                    ..SalienceConfig::default()
                });

            let strategy = SalienceCompactionStrategy::new(
                Box::new(FixedAbridgeScorer(score_val)),
                salience_cfg,
            );
            let engine = CompactionEngine::new(
                HookRunner::from_config(&HookDiscoveryConfig::disabled()),
                Box::new(GeminiAdapter),
                Box::new(strategy),
                Some(Box::new(DeterministicOverflowFallback)),
            );

            let res = engine.compact(CompactionRequest {
                compaction_id: None,
                session_id: format!("sess-{label}-{mode_label}"),
                thread_id: None,
                parent_thread_id: None,
                run_id: None,
                project: None,
                provider: ProviderKind::Gemini,
                model: "gemini-4-neon".to_owned(),
                trigger: CompactionTrigger::Auto,
                tokens_before: None,
                target_tokens,
                cwd: None,
                transcript_path: None,
                issue_ids: Vec::new(),
                active_skills: Vec::new(),
                rehydrate_budget_tokens: None,
                profile: profile.clone(),
                pinned_context: Vec::new(),
                messages: decoded.messages,
            });

            let encoded = adapter
                .encode_payload(decoded.envelope, res.messages)
                .expect("encode gemini");
            validate_gemini_function_response_schema(&encoded).unwrap_or_else(|err| {
                panic!("schema violation under profile={label} mode={mode_label}: {err}\npayload={encoded}")
            });

            // In the abridge-band case under non-strip profiles, verify exact compaction semantics:
            // - snake_case single inline_data -> parts omitted + note in response.output
            // - snake_case mixed parts -> file_data & invalid bare video_metadata stripped, parts omitted, note in response.compaction_note
            // - camelCase inlineData + fileData -> parts omitted + note in response.result
            // - top-level model inlineData/inline_data -> replaced with {"text": "[image omitted by compaction]"}
            if mode_label == "abridge-band"
                && profile.as_ref().is_none_or(|p| {
                    p.reasoning_policy != ReasoningPolicy::StripThinkingAndToolTraces
                })
            {
                let out_contents = encoded["request"]["contents"].as_array().unwrap();

                let snake_inline_fr = out_contents
                    .iter()
                    .find_map(|m| {
                        m.get("parts")?.as_array()?.iter().find_map(|p| {
                            let fr = p.get("function_response")?;
                            (fr.get("id")?.as_str()? == "call-snake-inline").then_some(fr)
                        })
                    })
                    .expect("expected abridged call-snake-inline function_response");
                assert!(snake_inline_fr.get("parts").is_none());
                assert!(
                    snake_inline_fr["response"]["output"]
                        .as_str()
                        .unwrap()
                        .contains("[image omitted by compaction]")
                );

                let snake_mixed_fr = out_contents
                    .iter()
                    .find_map(|m| {
                        m.get("parts")?.as_array()?.iter().find_map(|p| {
                            let fr = p.get("function_response")?;
                            (fr.get("id")?.as_str()? == "call-snake-mixed").then_some(fr)
                        })
                    })
                    .expect("expected abridged call-snake-mixed function_response");
                assert!(
                    snake_mixed_fr.get("parts").is_none(),
                    "invalid bare video_metadata in function_response.parts must be stripped and empty parts omitted: {snake_mixed_fr}"
                );
                assert!(
                    snake_mixed_fr["response"]["compaction_note"]
                        .as_str()
                        .unwrap()
                        .contains("[media omitted by compaction: video/mp4]")
                );

                let camel_fr = out_contents
                    .iter()
                    .find_map(|m| {
                        m.get("parts")?.as_array()?.iter().find_map(|p| {
                            let fr = p.get("functionResponse")?;
                            (fr.get("id")?.as_str()? == "call-camel-media").then_some(fr)
                        })
                    })
                    .expect("expected abridged call-camel-media functionResponse");
                assert!(camel_fr.get("parts").is_none());
                assert!(
                    camel_fr["response"]["result"]
                        .as_str()
                        .unwrap()
                        .contains("[2 media parts omitted by compaction]")
                );

                let top_level_model_replaced = out_contents.iter().any(|m| {
                    m.get("role").and_then(Value::as_str) == Some("model")
                        && m.get("parts").and_then(Value::as_array).is_some_and(|ps| {
                            ps.len() == 3
                                && ps[0]
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .is_some_and(|t| t.contains("Rendered diagnostic charts"))
                                && ps[1..].iter().all(|p| {
                                    p.get("text").and_then(Value::as_str)
                                        == Some("[image omitted by compaction]")
                                        && p.get("inlineData").is_none()
                                        && p.get("inline_data").is_none()
                                })
                        })
                });
                assert!(
                    top_level_model_replaced,
                    "top-level model inlineData/inline_data must still be replaced with text parts under {label}"
                );
            }
        }
    }

    // Also verify DeterministicOverflowFallback directly under tight budget pressure.
    let envelope = cloud_code_envelope(
        "sess-overflow-fallback",
        build_multimodal_function_response_contents(),
    );
    let adapter = GeminiAdapter;
    let decoded = adapter.decode_payload(envelope).expect("decode gemini");
    struct AlwaysFailStrategy;
    impl agent_compaction::engine::CompactionStrategy for AlwaysFailStrategy {
        fn compact(
            &self,
            _plan: &agent_compaction::engine::CompactionPlan<'_>,
        ) -> Result<
            agent_compaction::engine::StrategyOutput,
            agent_compaction::engine::CompactionError,
        > {
            Err(agent_compaction::engine::CompactionError::StrategyFailed(
                "force overflow fallback".to_owned(),
            ))
        }
    }
    let engine = CompactionEngine::new(
        HookRunner::from_config(&HookDiscoveryConfig::disabled()),
        Box::new(GeminiAdapter),
        Box::new(AlwaysFailStrategy),
        Some(Box::new(DeterministicOverflowFallback)),
    );
    let res = engine.compact(CompactionRequest {
        compaction_id: None,
        session_id: "sess-overflow-fallback".to_owned(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ProviderKind::Gemini,
        model: "gemini-4-neon".to_owned(),
        trigger: CompactionTrigger::Overflow,
        tokens_before: None,
        target_tokens: 2_500,
        cwd: None,
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: Vec::new(),
        rehydrate_budget_tokens: None,
        profile: None,
        pinned_context: Vec::new(),
        messages: decoded.messages,
    });
    let encoded = adapter
        .encode_payload(decoded.envelope, res.messages)
        .expect("encode gemini");
    validate_gemini_function_response_schema(&encoded)
        .expect("DeterministicOverflowFallback must preserve Gemini FunctionResponsePart schema");

    // Also verify default HeuristicScorer under budget pressure.
    let envelope2 = cloud_code_envelope(
        "sess-heuristic-budget",
        build_multimodal_function_response_contents(),
    );
    let decoded2 = adapter.decode_payload(envelope2).expect("decode gemini");
    let engine2 = CompactionEngine::new(
        HookRunner::from_config(&HookDiscoveryConfig::disabled()),
        Box::new(GeminiAdapter),
        Box::new(SalienceCompactionStrategy::new(
            Box::new(HeuristicScorer),
            SalienceConfig {
                preserve_recent: 1,
                ..SalienceConfig::default()
            },
        )),
        Some(Box::new(DeterministicOverflowFallback)),
    );
    let res2 = engine2.compact(CompactionRequest {
        compaction_id: None,
        session_id: "sess-heuristic-budget".to_owned(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ProviderKind::Gemini,
        model: "gemini-4-neon".to_owned(),
        trigger: CompactionTrigger::Auto,
        tokens_before: None,
        target_tokens: 2_500,
        cwd: None,
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: Vec::new(),
        rehydrate_budget_tokens: None,
        profile: None,
        pinned_context: Vec::new(),
        messages: decoded2.messages,
    });
    let encoded2 = adapter
        .encode_payload(decoded2.envelope, res2.messages)
        .expect("encode gemini");
    validate_gemini_function_response_schema(&encoded2)
        .expect("HeuristicScorer compaction must preserve Gemini FunctionResponsePart schema");
}

#[test]
fn cloud_code_proxy_compacting_multimodal_function_response_passes_strict_gemini_schema() {
    let sse_ok = "data: {\"response\":{\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"All valid.\"}]}}]}}\n\n";
    let upstream = MockUpstream::start(move |req, stream| {
        let parsed: Value = serde_json::from_slice(&req.body).expect("valid JSON");
        if let Err(err) = validate_gemini_function_response_schema(&parsed) {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &json!({
                    "error": {
                        "code": 400,
                        "message": err,
                        "status": "INVALID_ARGUMENT"
                    }
                }),
            );
            return;
        }
        write_sse_response(stream, sse_ok);
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.mode = ProxyMode::Proactive;
    cfg.threshold_tokens = 1_500;
    cfg.target_tokens = 1_000;
    cfg.threshold_tokens_explicit = true;
    cfg.target_tokens_explicit = true;
    cfg.hook_discovery = HookDiscoveryConfig::disabled();
    cfg.strategy_factory = Some(Arc::new(|| {
        Box::new(SalienceCompactionStrategy::new(
            Box::new(FixedAbridgeScorer(0.35)),
            SalienceConfig {
                preserve_recent: 1,
                ..SalienceConfig::default()
            },
        ))
    }));

    let proxy = ProxyServer::start(cfg).expect("start proxy");

    let req_body = cloud_code_envelope(
        "agy-fn-resp-media-sess",
        build_multimodal_function_response_contents(),
    );
    let raw_len = serde_json::to_vec(&req_body).unwrap().len();
    let (status, ct, body) = send_post_json(
        proxy.local_addr(),
        "/v1internal:streamGenerateContent?alt=sse",
        &req_body,
    );
    assert_eq!(
        status,
        200,
        "upstream must accept compacted Gemini payload without 400 INVALID_ARGUMENT, got body: {}",
        String::from_utf8_lossy(&body)
    );
    assert!(ct.contains("text/event-stream"));
    assert_eq!(String::from_utf8_lossy(&body), sse_ok);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 1);
    assert!(
        recorded[0].body.len() < raw_len,
        "expected compacted request body ({}) < original ({raw_len})",
        recorded[0].body.len()
    );
    let forwarded: Value = serde_json::from_slice(&recorded[0].body).unwrap();
    validate_gemini_function_response_schema(&forwarded).unwrap();
}
