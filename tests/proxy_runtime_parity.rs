use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use clap::Parser;
use rcgen::generate_simple_self_signed;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use serde_json::{Value, json};
use tempfile::TempDir;

use agent_compaction::cli::{Cli, run as run_cli};
use agent_compaction::proxy::{ProxyConfig, ProxyServer, RouteRule, UpstreamUrl};
use agent_compaction::scoring::{
    HttpSalienceScorer, SalienceScorer, ScoreCandidate, ScoreRequest, ScorerConfig,
};
use agent_compaction::telemetry::{CompactionTelemetryEvent, TelemetrySink};

#[derive(Debug, Clone)]
struct RecordedRequest {
    target: String,
    body: Vec<u8>,
}

fn read_http_from_stream<S: Read>(stream: &mut S) -> Option<RecordedRequest> {
    let mut reader = BufReader::new(stream);
    let mut first_line = String::new();
    if reader.read_line(&mut first_line).ok()? == 0 {
        return None;
    }
    let trimmed = first_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.splitn(3, ' ');
    let _method = parts.next()?;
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

    Some(RecordedRequest { target, body })
}

struct MockHttpServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<RecordedRequest>>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl MockHttpServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&RecordedRequest, &mut TcpStream) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock http");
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
                    let mut clone = match stream.try_clone() {
                        Ok(c) => c,
                        Err(_) => continue,
                    };
                    if let Some(req) = read_http_from_stream(&mut clone) {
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

    fn url_str(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn url(&self) -> UpstreamUrl {
        UpstreamUrl::parse(&self.url_str()).expect("upstream url")
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.recorded.lock().unwrap().clone()
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct MockTlsServer {
    addr: SocketAddr,
    cert_pem: String,
    shutdown: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<RecordedRequest>>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl MockTlsServer {
    fn start<F>(handler: F) -> Self
    where
        F: Fn(&RecordedRequest, &mut StreamOwned<ServerConnection, TcpStream>)
            + Send
            + Sync
            + 'static,
    {
        let certified =
            generate_simple_self_signed(vec!["localhost".to_owned(), "127.0.0.1".to_owned()])
                .expect("generate self-signed cert");
        let cert_pem = certified.cert.pem();
        let cert_der: CertificateDer<'static> = certified.cert.der().clone();
        let key_der =
            PrivateKeyDer::try_from(certified.key_pair.serialize_der()).expect("private key der");

        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let server_cfg = Arc::new(
            ServerConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .expect("tls versions")
                .with_no_client_auth()
                .with_single_cert(vec![cert_der], key_der)
                .expect("server cert"),
        );

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock tls");
        let addr = listener.local_addr().expect("tls addr");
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
                if let Ok(tcp) = conn {
                    if s_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(tls_conn) = ServerConnection::new(Arc::clone(&server_cfg)) else {
                        continue;
                    };
                    let mut tls_stream = StreamOwned::new(tls_conn, tcp);
                    if let Some(req) = read_http_from_stream(&mut tls_stream) {
                        rec_clone.lock().unwrap().push(req.clone());
                        handler(&req, &mut tls_stream);
                    }
                }
            }
        });

        Self {
            addr,
            cert_pem,
            shutdown,
            recorded,
            thread: Some(thread),
        }
    }

    fn url_str(&self) -> String {
        format!("https://{}", self.addr)
    }

    fn url(&self) -> UpstreamUrl {
        UpstreamUrl::parse(&self.url_str()).expect("tls upstream url")
    }

    fn requests(&self) -> Vec<RecordedRequest> {
        self.recorded.lock().unwrap().clone()
    }
}

impl Drop for MockTlsServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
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

fn make_large_responses_payload(turns: usize) -> Value {
    let mut input = Vec::new();
    for idx in 0..turns {
        let role = if idx % 2 == 0 { "user" } else { "assistant" };
        let filler = format!("resp-turn-{idx} {}", "omega psi chi phi ".repeat(25));
        input.push(json!({
            "type": "message",
            "role": role,
            "content": [{"type": "input_text", "text": filler}]
        }));
    }
    json!({
        "model": "gpt-responses-test",
        "input": input,
        "stream": true
    })
}

#[test]
fn https_upstream_forwarding_and_sse_streaming_with_ca_cert() {
    let dir = TempDir::new().expect("tempdir");
    let tls_upstream = MockTlsServer::start(|req, stream| {
        if req.target.starts_with("/v1/stream") {
            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.flush();
            let _ = stream.write_all(b"event: message_start\ndata: {\"ok\":1}\n\n");
            let _ = stream.flush();
            thread::sleep(Duration::from_millis(15));
            let _ = stream.write_all(b"event: message_stop\ndata: {\"ok\":2}\n\n");
            let _ = stream.flush();
        } else {
            let body = format!(r#"{{"tls":"ok","target":"{}"}}"#, req.target);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let ca_path = dir.path().join("test-ca.pem");
    fs::write(&ca_path, &tls_upstream.cert_pem).expect("write ca cert");

    // 1. With --ca-cert, HTTPS forwarding and SSE streaming both succeed.
    let mut cfg = ProxyConfig::new("127.0.0.1:0", tls_upstream.url());
    cfg.ca_cert = Some(ca_path.clone());
    let handle = ProxyServer::start(cfg).expect("start https proxy");

    let (status, _, body) = send_raw_http(
        handle.local_addr(),
        b"GET /v1/models?all=1 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(status, 200);
    let parsed: Value = serde_json::from_slice(&body).expect("json body");
    assert_eq!(parsed["tls"], "ok");
    assert_eq!(parsed["target"], "/v1/models?all=1");

    let (sse_status, sse_headers, sse_body) = send_raw_http(
        handle.local_addr(),
        b"GET /v1/stream HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(sse_status, 200);
    assert!(
        sse_headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("content-type") && v.contains("text/event-stream"))
    );
    assert_eq!(
        String::from_utf8_lossy(&sse_body),
        "event: message_start\ndata: {\"ok\":1}\n\nevent: message_stop\ndata: {\"ok\":2}\n\n"
    );
    assert_eq!(tls_upstream.requests().len(), 2);
    handle.shutdown();

    // 2. Without --ca-cert, default WebPKI verification rejects the self-signed cert (502).
    let unverified_cfg = ProxyConfig::new("127.0.0.1:0", tls_upstream.url());
    let unverified_handle = ProxyServer::start(unverified_cfg).expect("start unverified proxy");
    let (err_status, _, _) = send_raw_http(
        unverified_handle.local_addr(),
        b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(err_status, 502);
    unverified_handle.shutdown();
}

#[test]
fn multi_route_longest_prefix_stripping_fallback_404_and_port_file() {
    let dir = TempDir::new().expect("tempdir");

    let v1_upstream = MockHttpServer::start(|req, stream| {
        let body = format!("v1:{}", req.target);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let v1_beta_upstream = MockHttpServer::start(|req, stream| {
        let body = format!("v1beta:{}", req.target);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let fallback_upstream = MockHttpServer::start(|req, stream| {
        let body = format!("fallback:{}", req.target);
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    // 1. Routes-only proxy (no --upstream) with --port-file: unmatched routes return 404.
    let port_file = dir.path().join("nested").join("proxy.port");
    let routes = vec![
        RouteRule::parse(&format!("/v1={}", v1_upstream.url_str())).expect("v1 route"),
        RouteRule::parse(&format!("/v1/beta={}", v1_beta_upstream.url_str()))
            .expect("v1beta route"),
    ];
    let mut cfg = ProxyConfig::with_routes("127.0.0.1:0", routes.clone());
    cfg.port_file = Some(port_file.clone());

    let handle = ProxyServer::start(cfg).expect("start multi-route proxy");

    // Verify atomic --port-file matches bound listener port.
    let port_raw = fs::read_to_string(&port_file).expect("read port file");
    assert!(port_raw.ends_with('\n'));
    let written_port: u16 = port_raw.trim().parse().expect("parse port");
    assert_eq!(written_port, handle.local_addr().port());

    // Prefix stripping with path and query string.
    let (s1, _, b1) = send_raw_http(
        handle.local_addr(),
        b"GET /v1/chat/completions?stream=true HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(s1, 200);
    assert_eq!(
        String::from_utf8_lossy(&b1),
        "v1:/chat/completions?stream=true"
    );

    // Longest-prefix match (/v1/beta beats /v1).
    let (s2, _, b2) = send_raw_http(
        handle.local_addr(),
        b"GET /v1/beta/models?key=abc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(s2, 200);
    assert_eq!(String::from_utf8_lossy(&b2), "v1beta:/models?key=abc");

    // Exact prefix match and prefix + query match.
    let (s3, _, b3) = send_raw_http(
        handle.local_addr(),
        b"GET /v1 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(s3, 200);
    assert_eq!(String::from_utf8_lossy(&b3), "v1:/");

    let (s4, _, b4) = send_raw_http(
        handle.local_addr(),
        b"GET /v1?foo=1 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(s4, 200);
    assert_eq!(String::from_utf8_lossy(&b4), "v1:/?foo=1");

    // Boundary check: /v10/other must NOT match /v1 -> 404 Not Found.
    let (s5, _, _) = send_raw_http(
        handle.local_addr(),
        b"GET /v10/other HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(s5, 404);
    handle.shutdown();

    // 2. Routes + default --upstream fallback.
    let mut cfg_fb = ProxyConfig::new("127.0.0.1:0", fallback_upstream.url());
    cfg_fb.routes = routes;
    let fb_handle = ProxyServer::start(cfg_fb).expect("start fallback proxy");

    let (s6, _, b6) = send_raw_http(
        fb_handle.local_addr(),
        b"GET /v10/other?x=9 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(s6, 200);
    assert_eq!(String::from_utf8_lossy(&b6), "fallback:/v10/other?x=9");
    fb_handle.shutdown();

    // 3. Startup error when neither --upstream nor --route is given.
    let empty_cfg = ProxyConfig::with_routes("127.0.0.1:0", Vec::new());
    assert!(ProxyServer::start(empty_cfg).is_err());

    let cli = Cli::try_parse_from(["agent-compaction", "proxy", "--listen", "127.0.0.1:0"])
        .expect("parse cli");
    let err = run_cli(cli).expect_err("proxy without upstream or route should error");
    assert!(err.contains("--upstream") || err.contains("--route"));
}

#[test]
fn pluggable_http_salience_scorer_primary_fallback_and_heuristic_fail_open() {
    let dir = TempDir::new().expect("tempdir");

    // Primary scorer returns custom scores: keep g0 (0.99), drop g1..g6 (0.01).
    let primary_scorer = MockHttpServer::start(|req, stream| {
        let parsed: Value = serde_json::from_slice(&req.body).expect("score req json");
        let mut map = serde_json::Map::new();
        for cand in parsed["candidates"].as_array().unwrap() {
            let id = cand["id"].as_str().unwrap();
            let preview = cand["preview"].as_str().unwrap_or("");
            let score = if preview.contains("turn-0") {
                0.99
            } else {
                0.01
            };
            map.insert(id.to_owned(), json!(score));
        }
        let body = serde_json::to_string(&json!({ "scores": map })).unwrap();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    // Failing primary (500) + working fallback scorer.
    let failing_scorer = MockHttpServer::start(|_req, stream| {
        let body = r#"{"error":"overloaded"}"#;
        let resp = format!(
            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let bad_json_scorer = MockHttpServer::start(|_req, stream| {
        let body = "not-valid-json{{{";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let fallback_scorer = MockHttpServer::start(|req, stream| {
        let parsed: Value = serde_json::from_slice(&req.body).expect("fallback req json");
        let mut map = serde_json::Map::new();
        for cand in parsed["candidates"].as_array().unwrap() {
            let id = cand["id"].as_str().unwrap();
            let preview = cand["preview"].as_str().unwrap_or("");
            let score = if preview.contains("turn-2") {
                0.99
            } else {
                0.01
            };
            map.insert(id.to_owned(), json!(score));
        }
        let body = serde_json::to_string(&json!({ "scores": map })).unwrap();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let upstream = MockHttpServer::start(|_req, stream| {
        let body = r#"{"ok":true}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    // A. Proxy with primary scorer -> primary receives POST and turn-0 is kept.
    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 250;
    cfg.target_tokens = 400;
    cfg.scorer_config = Some(ScorerConfig {
        scorer_url: Some(format!("{}/score", primary_scorer.url_str())),
        scorer_fallback_url: None,
        model: None,
        timeout_ms: 2_000,
        ca_cert: None,
        api_key: None,
    });
    let handle = ProxyServer::start(cfg).expect("start proxy with primary scorer");

    let payload = make_large_openai_payload(14);
    let (status, _, _) = send_post_json(
        handle.local_addr(),
        "/v1/chat/completions",
        "sess-scorer-1",
        &payload,
    );
    assert_eq!(status, 200);
    assert_eq!(primary_scorer.requests().len(), 1);
    assert_eq!(primary_scorer.requests()[0].target, "/score");
    handle.shutdown();

    // B. Primary 500 -> Fallback scorer succeeds.
    let mut cfg_fb = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg_fb.threshold_tokens = 250;
    cfg_fb.target_tokens = 400;
    cfg_fb.scorer_config = Some(ScorerConfig {
        scorer_url: Some(format!("{}/score", failing_scorer.url_str())),
        scorer_fallback_url: Some(format!("{}/fallback", fallback_scorer.url_str())),
        model: None,
        timeout_ms: 2_000,
        ca_cert: None,
        api_key: None,
    });
    let handle_fb = ProxyServer::start(cfg_fb).expect("start proxy with fallback scorer");
    let (status_fb, _, _) = send_post_json(
        handle_fb.local_addr(),
        "/v1/chat/completions",
        "sess-scorer-2",
        &payload,
    );
    assert_eq!(status_fb, 200);
    assert_eq!(failing_scorer.requests().len(), 1);
    assert_eq!(fallback_scorer.requests().len(), 1);
    assert_eq!(fallback_scorer.requests()[0].target, "/fallback");
    handle_fb.shutdown();

    // C. Primary 500 + Fallback invalid JSON -> fails open to local HeuristicScorer cleanly.
    let mut cfg_local = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg_local.threshold_tokens = 250;
    cfg_local.target_tokens = 300;
    cfg_local.scorer_config = Some(ScorerConfig {
        scorer_url: Some(format!("{}/score", failing_scorer.url_str())),
        scorer_fallback_url: Some(format!("{}/bad", bad_json_scorer.url_str())),
        model: None,
        timeout_ms: 2_000,
        ca_cert: None,
        api_key: None,
    });
    let handle_local = ProxyServer::start(cfg_local).expect("start proxy with fail-open scorer");
    let (status_local, _, _) = send_post_json(
        handle_local.local_addr(),
        "/v1/chat/completions",
        "sess-scorer-3",
        &payload,
    );
    assert_eq!(status_local, 200);
    assert_eq!(handle_local.stats().compactions_applied, 1);
    assert_eq!(bad_json_scorer.requests().len(), 1);
    handle_local.shutdown();

    // D. CLI `compact --scorer-url --scorer-fallback-url --scorer-timeout-ms` works end-to-end.
    let input_path = dir.path().join("input.json");
    fs::write(&input_path, serde_json::to_vec(&payload).unwrap()).unwrap();
    let cli = Cli::try_parse_from([
        "agent-compaction",
        "compact",
        "--input",
        input_path.to_str().unwrap(),
        "--target-tokens",
        "350",
        "--scorer-url",
        &format!("{}/score", failing_scorer.url_str()),
        "--scorer-fallback-url",
        &format!("{}/fallback", fallback_scorer.url_str()),
        "--scorer-timeout-ms",
        "2000",
        "--stats",
    ])
    .expect("parse compact cli");
    let out = run_cli(cli).expect("run compact cli");
    let out_json: Value = serde_json::from_str(&out).expect("compact json");
    assert_eq!(out_json["outcome"], "applied");
    assert_eq!(fallback_scorer.requests().len(), 2);

    // E. HTTPS HttpSalienceScorer with custom CA cert.
    let tls_scorer = MockTlsServer::start(|_req, stream| {
        let body = r#"{"scores":{"g0":0.88}}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });
    let ca_path = dir.path().join("scorer-ca.pem");
    fs::write(&ca_path, &tls_scorer.cert_pem).expect("write scorer ca");
    let tls_cfg = agent_compaction::proxy::build_tls_client_config(Some(&ca_path)).expect("tls");
    let https_scorer =
        HttpSalienceScorer::new(format!("{}/score", tls_scorer.url_str())).with_tls_config(tls_cfg);
    let scores = https_scorer
        .score(&ScoreRequest {
            goal: "test".to_owned(),
            candidates: vec![ScoreCandidate {
                id: "g0".to_owned(),
                content_key: 1,
                preview: "hello".to_owned(),
                tokens: 5,
                role: "user".to_owned(),
                is_mutating: false,
                has_error: false,
                position_ratio: 0.5,
            }],
        })
        .expect("https scorer call");
    assert_eq!(scores.get("g0"), Some(&0.88));
}

#[test]
fn websocket_upgrade_returns_426_without_forwarding_upstream() {
    let upstream = MockHttpServer::start(|_req, stream| {
        let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    });

    let cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    let handle = ProxyServer::start(cfg).expect("start ws proxy");

    let ws_req = concat!(
        "GET /v1/responses HTTP/1.1\r\n",
        "Host: 127.0.0.1\r\n",
        "Connection: keep-alive, Upgrade\r\n",
        "Upgrade: WebSocket\r\n",
        "Sec-WebSocket-Version: 13\r\n",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n",
        "\r\n"
    );
    let (status, headers, body) = send_raw_http(handle.local_addr(), ws_req.as_bytes());

    assert_eq!(status, 426);
    assert!(
        headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("connection") && v.eq_ignore_ascii_case("close"))
    );
    let body_json: Value = serde_json::from_slice(&body).expect("426 json body");
    assert_eq!(body_json["error"]["type"], "upgrade_required");
    assert_eq!(handle.stats().websocket_rejections, 1);
    assert!(
        upstream.requests().is_empty(),
        "WebSocket upgrade must never be forwarded to upstream"
    );

    handle.shutdown();
}

#[test]
fn sse_response_failed_overflow_retries_once_and_streams_success() {
    let dir = TempDir::new().expect("tempdir");
    let log_path = dir.path().join("sse-overflow.jsonl");
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = Arc::clone(&attempts);

    let upstream = MockHttpServer::start(move |_req, stream| {
        let attempt = attempts_clone.fetch_add(1, Ordering::SeqCst);
        if attempt == 0 {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(head.as_bytes());
            let ev1 = b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\n";
            let _ = stream.write_all(format!("{:x}\r\n", ev1.len()).as_bytes());
            let _ = stream.write_all(ev1);
            let _ = stream.write_all(b"\r\n");
            let ev2 = b"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"Your input exceeds the context window of this model\"}}}\n\n";
            let _ = stream.write_all(format!("{:x}\r\n", ev2.len()).as_bytes());
            let _ = stream.write_all(ev2);
            let _ = stream.write_all(b"\r\n0\r\n\r\n");
            let _ = stream.flush();
        } else {
            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(
                b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_2\"}}\n\n",
            );
            let _ = stream.write_all(
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"ok-after-sse-retry\"}\n\n",
            );
            let _ = stream.flush();
        }
    });

    let mut cfg = ProxyConfig::new("127.0.0.1:0", upstream.url());
    cfg.threshold_tokens = 1_000_000; // Let initial request hit upstream and trigger SSE overflow.
    cfg.target_tokens = 200;
    cfg.telemetry = Some(Arc::new(TelemetrySink::new(
        &log_path,
        "agent-compaction/v1",
    )));

    let handle = ProxyServer::start(cfg).expect("start sse overflow proxy");

    let payload = make_large_responses_payload(14);
    let orig_len = payload["input"].as_array().unwrap().len();
    let (status, headers, body) = send_post_json(
        handle.local_addr(),
        "/v1/responses",
        "sess-sse-ovf",
        &payload,
    );

    assert_eq!(status, 200);
    assert!(
        headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("content-type") && v.contains("text/event-stream"))
    );
    let body_str = String::from_utf8_lossy(&body);
    assert!(body_str.contains("ok-after-sse-retry"));
    assert!(
        !body_str.contains("response.failed"),
        "failed attempt SSE bytes must not leak to client: {body_str}"
    );
    assert!(!body_str.contains("resp_1"));

    let stats = handle.stats();
    assert_eq!(stats.sse_overflow_retries, 1);
    assert_eq!(stats.overflow_retries, 1);

    let recorded = upstream.requests();
    assert_eq!(recorded.len(), 2);
    let retry_payload: Value = serde_json::from_slice(&recorded[1].body).expect("retry json");
    assert!(retry_payload["input"].as_array().unwrap().len() < orig_len);

    // Telemetry records overflow trigger + fallback outcome.
    let log_raw = fs::read_to_string(&log_path).expect("read sse overflow log");
    let event: CompactionTelemetryEvent =
        serde_json::from_str(log_raw.lines().next().expect("event line")).expect("parse event");
    assert_eq!(event.trigger.as_str(), "overflow");
    assert_eq!(event.outcome.as_str(), "fallback");

    handle.shutdown();
}
