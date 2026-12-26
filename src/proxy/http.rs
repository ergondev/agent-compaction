use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

/// Default maximum request body size eligible for JSON inspection/compaction (64 MiB).
pub const DEFAULT_MAX_COMPACT_BYTES: usize = 64 * 1024 * 1024;

/// Maximum error response body size buffered when checking for upstream overflow errors (1 MiB).
pub const MAX_OVERFLOW_ERROR_BODY_BYTES: usize = 1024 * 1024;

/// Maximum initial SSE bytes peeked before flushing to the client (64 KiB).
pub const MAX_SSE_PEEK_BYTES: usize = 64 * 1024;

/// Maximum number of initial SSE events inspected before flushing to the client.
const MAX_SSE_PEEK_EVENTS: usize = 4;

/// Maximum length of a chunked transfer-encoding size or trailer line (8 KiB).
const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;

/// Builds a rustls `ClientConfig` using Mozilla WebPKI roots plus an optional PEM CA bundle.
pub fn build_tls_client_config(ca_cert_path: Option<&Path>) -> Result<Arc<ClientConfig>, String> {
    let mut root_store = RootCertStore::empty();
    root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());

    if let Some(path) = ca_cert_path {
        let file = File::open(path)
            .map_err(|e| format!("failed to open CA cert '{}': {e}", path.display()))?;
        let mut reader = BufReader::new(file);
        let certs: Vec<_> = rustls_pemfile::certs(&mut reader)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("failed to parse PEM CA cert '{}': {e}", path.display()))?;
        if certs.is_empty() {
            return Err(format!(
                "CA cert file '{}' contains no PEM certificates",
                path.display()
            ));
        }
        let (added, _) = root_store.add_parsable_certificates(certs);
        if added == 0 {
            return Err(format!(
                "CA cert file '{}' contains no valid X.509 certificates",
                path.display()
            ));
        }
    }

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("failed to configure TLS protocol versions: {e}"))?
        .with_root_certificates(root_store)
        .with_no_client_auth();

    Ok(Arc::new(config))
}

/// Abstract upstream transport supporting both plaintext HTTP and rustls HTTPS.
pub enum UpstreamStream {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl UpstreamStream {
    /// Connects to `upstream` over plaintext TCP or TLS depending on `upstream.tls`.
    pub fn connect(
        upstream: &UpstreamUrl,
        tls_config: Option<&Arc<ClientConfig>>,
        timeout: Option<Duration>,
    ) -> io::Result<Self> {
        let tcp = match timeout {
            Some(dur) => {
                let addr_str = upstream.connect_addr();
                let addrs = addr_str.to_socket_addrs()?;
                let mut last_err = None;
                let mut connected = None;
                for addr in addrs {
                    match TcpStream::connect_timeout(&addr, dur) {
                        Ok(stream) => {
                            connected = Some(stream);
                            break;
                        }
                        Err(err) => last_err = Some(err),
                    }
                }
                match connected {
                    Some(stream) => stream,
                    None => {
                        return Err(last_err.unwrap_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidInput,
                                format!("could not resolve upstream address '{addr_str}'"),
                            )
                        }));
                    }
                }
            }
            None => TcpStream::connect(upstream.connect_addr())?,
        };
        let _ = tcp.set_nodelay(true);
        if let Some(dur) = timeout {
            let _ = tcp.set_read_timeout(Some(dur));
            let _ = tcp.set_write_timeout(Some(dur));
        }

        if upstream.tls {
            let cfg = match tls_config {
                Some(c) => Arc::clone(c),
                None => build_tls_client_config(None)
                    .map_err(|e| io::Error::other(format!("TLS config error: {e}")))?,
            };
            let server_name = ServerName::try_from(upstream.host.clone()).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid TLS server name '{}': {e}", upstream.host),
                )
            })?;
            let conn = ClientConnection::new(cfg, server_name)
                .map_err(|e| io::Error::other(format!("TLS handshake init failed: {e}")))?;
            Ok(Self::Tls(Box::new(StreamOwned::new(conn, tcp))))
        } else {
            Ok(Self::Plain(tcp))
        }
    }
}

impl Read for UpstreamStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for UpstreamStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

/// Parsed HTTP or HTTPS upstream base URL (`http(s)://host[:port][/base_path]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamUrl {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub base_path: String,
    pub host_header: String,
}

impl UpstreamUrl {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let (tls, default_port, rest) = if let Some(stripped) = trimmed.strip_prefix("http://") {
            (false, 80u16, stripped)
        } else if let Some(stripped) = trimmed.strip_prefix("https://") {
            (true, 443u16, stripped)
        } else {
            return Err(format!(
                "invalid upstream URL '{raw}': expected http:// or https://host[:port][/path]"
            ));
        };

        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };

        if authority.is_empty() {
            return Err(format!("invalid upstream URL '{raw}': missing host"));
        }

        let (host, port, host_header) = if authority.starts_with('[') {
            // IPv6 literal: [::1]:8080 or [::1]
            let end_bracket = authority
                .find(']')
                .ok_or_else(|| format!("invalid IPv6 upstream host '{authority}'"))?;
            let host_inner = &authority[1..end_bracket];
            let after = &authority[end_bracket + 1..];
            let port = if let Some(port_str) = after.strip_prefix(':') {
                port_str
                    .parse::<u16>()
                    .map_err(|e| format!("invalid upstream port '{port_str}': {e}"))?
            } else if after.is_empty() {
                default_port
            } else {
                return Err(format!("invalid upstream authority '{authority}'"));
            };
            (host_inner.to_owned(), port, authority.to_owned())
        } else if let Some((h, p)) = authority.rsplit_once(':') {
            let port = p
                .parse::<u16>()
                .map_err(|e| format!("invalid upstream port '{p}': {e}"))?;
            (h.to_owned(), port, authority.to_owned())
        } else {
            (authority.to_owned(), default_port, authority.to_owned())
        };

        let base_path = path_part.trim_end_matches('/').to_owned();
        Ok(Self {
            tls,
            host,
            port,
            base_path,
            host_header,
        })
    }

    pub fn scheme(&self) -> &'static str {
        if self.tls { "https" } else { "http" }
    }

    pub fn display_base(&self) -> String {
        format!("{}://{}{}", self.scheme(), self.host_header, self.base_path)
    }

    pub fn connect_addr(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// Joins `base_path` with an incoming request target (preserving query string).
    pub fn join_target(&self, request_target: &str) -> String {
        let target = if request_target.is_empty() {
            "/"
        } else {
            request_target
        };
        if self.base_path.is_empty() {
            if target.starts_with('/') {
                target.to_owned()
            } else {
                format!("/{target}")
            }
        } else if target.starts_with('/') {
            format!("{}{}", self.base_path, target)
        } else {
            format!("{}/{}", self.base_path, target)
        }
    }
}

/// Parsed incoming HTTP/1.1 request.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub target: String,
    pub version: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Returns `true` if this request asks for a WebSocket upgrade (`Upgrade: websocket` and
    /// `Connection` containing `upgrade`).
    pub fn is_websocket_upgrade(&self) -> bool {
        let has_ws_upgrade = self.headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("upgrade")
                && v.split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("websocket"))
        });
        if !has_ws_upgrade {
            return false;
        }
        self.headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("connection")
                && v.split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade"))
        })
    }
}

/// Parsed HTTP/1.1 response status line and headers.
#[derive(Debug, Clone)]
pub struct HttpResponseHead {
    pub version: String,
    pub status_code: u16,
    pub reason: String,
    pub headers: Vec<(String, String)>,
}

impl HttpResponseHead {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn is_chunked(&self) -> bool {
        self.headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        })
    }

    pub fn is_sse(&self) -> bool {
        self.header("content-type")
            .is_some_and(|v| v.to_ascii_lowercase().contains("text/event-stream"))
    }

    pub fn content_length(&self) -> Option<usize> {
        self.header("content-length")
            .and_then(|v| v.trim().parse::<usize>().ok())
    }
}

/// Reads an HTTP/1.1 request from `reader`. Returns `Ok(None)` on clean EOF before the request line.
pub fn read_http_request<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> io::Result<Option<HttpRequest>> {
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return Ok(None);
    }

    let mut parts = trimmed.splitn(3, ' ');
    let method = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing HTTP method"))?
        .to_owned();
    let target = parts
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing HTTP target"))?
        .to_owned();
    let version = parts.next().unwrap_or("HTTP/1.1").to_owned();

    let headers = read_headers(reader)?;

    let is_chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });

    let body = if is_chunked {
        read_chunked_body(reader, max_body_bytes)?
    } else if let Some(len) = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse::<usize>().ok())
    {
        if len > max_body_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("request body length {len} exceeds limit {max_body_bytes}"),
            ));
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest {
        method,
        target,
        version,
        headers,
        body,
    }))
}

/// Writes an HTTP/1.1 request to an upstream writer, stripping hop-by-hop headers.
pub fn write_upstream_request<W: Write>(
    stream: &mut W,
    upstream: &UpstreamUrl,
    req: &HttpRequest,
    body: &[u8],
) -> io::Result<()> {
    write_upstream_request_with_target(stream, upstream, req, &req.target, body)
}

/// Writes an HTTP/1.1 request to an upstream writer using an explicit forwarded request target.
pub fn write_upstream_request_with_target<W: Write>(
    stream: &mut W,
    upstream: &UpstreamUrl,
    req: &HttpRequest,
    forward_target: &str,
    body: &[u8],
) -> io::Result<()> {
    let target = upstream.join_target(forward_target);
    let extra_hop = collect_connection_header_tokens(&req.headers);

    let mut head = format!("{} {} HTTP/1.1\r\n", req.method, target);
    head.push_str(&format!("Host: {}\r\n", upstream.host_header));

    for (name, value) in &req.headers {
        if is_hop_by_hop(name, &extra_hop)
            || name.eq_ignore_ascii_case("host")
            || name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("expect")
        {
            continue;
        }
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }

    if !body.is_empty() || matches!(req.method.as_str(), "POST" | "PUT" | "PATCH" | "DELETE") {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("Connection: close\r\n\r\n");

    stream.write_all(head.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()
}

/// Reads an HTTP/1.1 response status line and headers from `reader`.
pub fn read_response_head<R: BufRead>(reader: &mut R) -> io::Result<HttpResponseHead> {
    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line)?;
    if n == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "upstream closed connection before response status line",
        ));
    }
    let trimmed = status_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.splitn(3, ' ');
    let version = parts.next().unwrap_or("HTTP/1.1").to_owned();
    let status_code = parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid HTTP status code"))?;
    let reason = parts.next().unwrap_or("").to_owned();
    let headers = read_headers(reader)?;

    Ok(HttpResponseHead {
        version,
        status_code,
        reason,
        headers,
    })
}

/// Reads a bounded HTTP response body (for buffering 400/413/422 error payloads).
pub fn read_response_body_bounded<R: BufRead>(
    reader: &mut R,
    head: &HttpResponseHead,
    max_bytes: usize,
) -> io::Result<Vec<u8>> {
    if head.is_chunked() {
        read_chunked_body(reader, max_bytes)
    } else if let Some(len) = head.content_length() {
        let to_read = len.min(max_bytes);
        let mut buf = vec![0u8; to_read];
        reader.read_exact(&mut buf)?;
        Ok(buf)
    } else {
        let mut buf = Vec::new();
        reader.take(max_bytes as u64).read_to_end(&mut buf)?;
        Ok(buf)
    }
}

/// Writes a buffered HTTP response to `client`, stripping hop-by-hop headers.
pub fn write_buffered_response(
    client: &mut TcpStream,
    head: &HttpResponseHead,
    body: &[u8],
) -> io::Result<()> {
    let extra_hop = collect_connection_header_tokens(&head.headers);
    let mut out = format!("{} {} {}\r\n", head.version, head.status_code, head.reason);
    for (name, value) in &head.headers {
        if is_hop_by_hop(name, &extra_hop) || name.eq_ignore_ascii_case("content-length") {
            continue;
        }
        out.push_str(name);
        out.push_str(": ");
        out.push_str(value);
        out.push_str("\r\n");
    }
    out.push_str(&format!("Content-Length: {}\r\n", body.len()));
    out.push_str("Connection: close\r\n\r\n");

    client.write_all(out.as_bytes())?;
    if !body.is_empty() {
        client.write_all(body)?;
    }
    client.flush()
}

/// Streams an upstream HTTP response (including SSE `text/event-stream`) directly to `client`,
/// flushing each chunk immediately without buffering the full body.
pub fn stream_response_to_client<R: BufRead>(
    client: &mut TcpStream,
    head: &HttpResponseHead,
    upstream_reader: &mut R,
    skip_body: bool,
) -> io::Result<()> {
    let upstream_chunked = head.is_chunked();
    write_streaming_response_head(client, head, upstream_chunked)?;

    if skip_body || head.status_code == 204 || head.status_code == 304 {
        return Ok(());
    }

    if upstream_chunked {
        stream_chunked_body(upstream_reader, client)
    } else if let Some(mut remaining) = head.content_length() {
        let mut buf = [0u8; 8192];
        while remaining > 0 {
            let to_read = remaining.min(buf.len());
            let n = upstream_reader.read(&mut buf[..to_read])?;
            if n == 0 {
                break;
            }
            client.write_all(&buf[..n])?;
            client.flush()?;
            remaining -= n;
        }
        Ok(())
    } else {
        let mut buf = [0u8; 8192];
        loop {
            let n = upstream_reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            client.write_all(&buf[..n])?;
            client.flush()?;
        }
        Ok(())
    }
}

fn write_streaming_response_head(
    client: &mut TcpStream,
    head: &HttpResponseHead,
    use_chunked: bool,
) -> io::Result<()> {
    let extra_hop = collect_connection_header_tokens(&head.headers);
    let mut out = format!("{} {} {}\r\n", head.version, head.status_code, head.reason);
    for (name, value) in &head.headers {
        if is_hop_by_hop(name, &extra_hop)
            || (use_chunked && name.eq_ignore_ascii_case("content-length"))
        {
            continue;
        }
        out.push_str(name);
        out.push_str(": ");
        out.push_str(value);
        out.push_str("\r\n");
    }
    if use_chunked {
        out.push_str("Transfer-Encoding: chunked\r\n");
    }
    out.push_str("Connection: close\r\n\r\n");

    client.write_all(out.as_bytes())?;
    client.flush()
}

/// Writes a simple plain-text error response from the proxy itself.
pub fn write_proxy_error(client: &mut TcpStream, status: u16, reason: &str, message: &str) {
    let body = message.as_bytes();
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = client.write_all(resp.as_bytes());
    let _ = client.write_all(body);
    let _ = client.flush();
}

/// Immediately rejects WebSocket upgrade requests with `426 Upgrade Required` so clients fall back
/// cleanly to HTTP SSE.
pub fn write_websocket_426(client: &mut TcpStream) {
    const BODY: &str = r#"{"error":{"type":"upgrade_required","message":"WebSocket upgrade is not supported by agent-compaction proxy; use HTTP SSE instead"}}"#;
    let resp = format!(
        "HTTP/1.1 426 Upgrade Required\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        BODY.len()
    );
    let _ = client.write_all(resp.as_bytes());
    let _ = client.write_all(BODY.as_bytes());
    let _ = client.flush();
}

fn has_context_or_input_qualifier(lower: &str) -> bool {
    const QUALIFIERS: &[&str] = &["context", "context_length", "n_ctx", "input", "prompt"];
    QUALIFIERS.iter().any(|q| lower.contains(q))
}

fn contains_output_max_tokens_marker(lower: &str) -> bool {
    let mut search_from = 0usize;
    while let Some(rel_idx) = lower[search_from..].find("max_tokens") {
        let after = search_from + rel_idx + "max_tokens".len();
        if !lower[after..].starts_with("_exceeded") {
            return true;
        }
        search_from = after;
    }
    false
}

fn is_output_token_limit_error(lower: &str) -> bool {
    const OUTPUT_MARKERS: &[&str] = &[
        "max tokens",
        "max_output_tokens",
        "max output tokens",
        "max_completion_tokens",
        "max completion tokens",
        "output tokens",
        "completion tokens",
        "completion output",
    ];
    let has_output_marker = contains_output_max_tokens_marker(lower)
        || OUTPUT_MARKERS.iter().any(|m| lower.contains(m));
    has_output_marker && !has_context_or_input_qualifier(lower)
}

fn has_token_or_context_qualifier(lower: &str) -> bool {
    const QUALIFIERS: &[&str] = &[
        "token",
        "context",
        "n_ctx",
        "prompt is too long",
        "prompt too long",
    ];
    QUALIFIERS.iter().any(|q| lower.contains(q))
}

fn is_non_token_unit_tail(tail: &str) -> bool {
    const NON_TOKEN_UNITS: &[&str] = &[
        "char", "byte", "item", "tool", "elem", "entry", "entries", "field", "prop", "key", "line",
        "word", "file", "message", "param", "arg", "kb", "mb", "gb",
    ];
    let first_word = tail
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .next()
        .unwrap_or("");
    NON_TOKEN_UNITS.iter().any(|u| first_word.starts_with(u))
}

fn has_non_token_generic_limit(lower: &str) -> bool {
    const LIMIT_MARKERS: &[&str] = &[
        "exceeds the maximum of ",
        "exceeds the maximum ",
        "maximum of ",
        "limit of ",
    ];
    LIMIT_MARKERS.iter().any(|marker| {
        let mut search_from = 0usize;
        while let Some(rel_idx) = lower[search_from..].find(marker) {
            let after_idx = search_from + rel_idx + marker.len();
            if let Some((_, consumed)) = parse_number_at_start(&lower[after_idx..]) {
                let tail = lower[after_idx + consumed..].trim_start();
                if is_non_token_unit_tail(tail) {
                    return true;
                }
            }
            search_from = after_idx;
        }
        false
    })
}

/// Detects context-length-exceeded / token-limit overflow text in a response or SSE payload.
pub fn is_overflow_message(body: &[u8]) -> bool {
    let lower = String::from_utf8_lossy(body).to_ascii_lowercase();
    if is_output_token_limit_error(&lower) {
        return false;
    }
    const PATTERNS: &[&str] = &[
        "context_length_exceeded",
        "context length exceeded",
        "context_window_exceeded",
        "maximum context length",
        "prompt is too long",
        "prompt too long",
        "input is too long",
        "too many tokens",
        "token limit",
        "exceeds the maximum number of tokens",
        "request too large",
        "context window",
        "max_tokens_exceeded",
        "exceeds n_ctx",
    ];
    if PATTERNS.iter().any(|p| lower.contains(p)) {
        return true;
    }
    if lower.contains("exceeds the maximum") {
        if has_non_token_generic_limit(&lower) {
            return false;
        }
        return has_token_or_context_qualifier(&lower);
    }
    false
}

/// Minimum context window token count accepted when parsing overflow error messages.
const MIN_PARSED_CONTEXT_WINDOW: u64 = 1_024;

/// Maximum context window token count accepted when parsing overflow error messages.
const MAX_PARSED_CONTEXT_WINDOW: u64 = 10_000_000;

/// Detects standard provider context-length-exceeded / overflow error responses (400/413/422/500).
pub fn is_overflow_error(status_code: u16, body: &[u8]) -> bool {
    matches!(status_code, 400 | 413 | 422 | 500) && is_overflow_message(body)
}

/// Extracts a model context-window token limit from common provider overflow error messages.
///
/// Requires explicit token/context qualifiers so generic validation errors (e.g. character,
/// byte, or tool-count limits) cannot poison the learned window. Matches case-insensitively,
/// strips thousands commas, and sanity-bounds results to `1_024..=10_000_000`.
pub fn parse_overflow_context_window(body: &[u8]) -> Option<u64> {
    const EXPLICIT_MARKERS: &[&str] = &[
        "in the context (",
        "context size (",
        "context window (",
        "maximum context length is ",
        "maximum context length:",
        "max_context_length:",
        "context window of ",
        "exceeds the maximum number of tokens (",
        "number of tokens allowed (",
        "context (",
        "n_ctx=",
        "n_ctx:",
        "n_ctx ",
    ];
    const GENERIC_MARKERS: &[&str] = &["limit of ", "maximum of "];
    let lower = String::from_utf8_lossy(body).to_ascii_lowercase();
    if is_output_token_limit_error(&lower) || !has_token_or_context_qualifier(&lower) {
        return None;
    }
    find_valid_number_after_markers(
        &lower,
        EXPLICIT_MARKERS,
        MIN_PARSED_CONTEXT_WINDOW,
        MAX_PARSED_CONTEXT_WINDOW,
    )
    .or_else(|| {
        find_valid_number_after_generic_markers(
            &lower,
            GENERIC_MARKERS,
            MIN_PARSED_CONTEXT_WINDOW,
            MAX_PARSED_CONTEXT_WINDOW,
        )
    })
    .or_else(|| {
        find_number_before_maximum(&lower, MIN_PARSED_CONTEXT_WINDOW, MAX_PARSED_CONTEXT_WINDOW)
    })
}

/// Extracts the upstream-reported prompt token count from common overflow error messages.
pub fn parse_overflow_prompt_tokens(body: &[u8]) -> Option<u64> {
    const MARKERS: &[&str] = &[
        "prompt (",
        "prompt is too long:",
        "prompt is ",
        "resulted in ",
        "input has ",
    ];
    let lower = String::from_utf8_lossy(body).to_ascii_lowercase();
    for marker in MARKERS {
        let mut search_from = 0usize;
        while let Some(rel_idx) = lower[search_from..].find(marker) {
            let after_idx = search_from + rel_idx + marker.len();
            if let Some((num, consumed)) = parse_number_at_start(&lower[after_idx..]) {
                let tail = lower[after_idx + consumed..].trim_start();
                if num > 0 && tail.starts_with("token") {
                    return Some(num);
                }
            }
            search_from = after_idx;
        }
    }
    None
}

fn parse_number_at_start(s: &str) -> Option<(u64, usize)> {
    let trimmed_len = s.len() - s.trim_start().len();
    let rest = &s[trimmed_len..];
    let mut digits = String::new();
    let mut consumed = 0usize;
    let mut saw_digit = false;
    for ch in rest.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
            saw_digit = true;
            consumed += ch.len_utf8();
        } else if ch == ',' && saw_digit {
            consumed += ch.len_utf8();
        } else {
            break;
        }
    }
    if !saw_digit {
        return None;
    }
    let val = digits.parse::<u64>().ok()?;
    Some((val, trimmed_len + consumed))
}

fn find_valid_number_after_markers(
    lower: &str,
    markers: &[&str],
    min: u64,
    max: u64,
) -> Option<u64> {
    for marker in markers {
        let mut search_from = 0usize;
        while let Some(rel_idx) = lower[search_from..].find(marker) {
            let after_idx = search_from + rel_idx + marker.len();
            if let Some((num, _)) = parse_number_at_start(&lower[after_idx..])
                && (min..=max).contains(&num)
            {
                return Some(num);
            }
            search_from = after_idx;
        }
    }
    None
}

fn find_valid_number_after_generic_markers(
    lower: &str,
    markers: &[&str],
    min: u64,
    max: u64,
) -> Option<u64> {
    for marker in markers {
        let mut search_from = 0usize;
        while let Some(rel_idx) = lower[search_from..].find(marker) {
            let marker_start = search_from + rel_idx;
            let after_idx = marker_start + marker.len();
            if let Some((num, consumed)) = parse_number_at_start(&lower[after_idx..])
                && (min..=max).contains(&num)
            {
                let tail = lower[after_idx + consumed..].trim_start();
                if tail.starts_with("token") {
                    return Some(num);
                }
                if !is_non_token_unit_tail(tail) {
                    let mut prefix_start = marker_start.saturating_sub(32);
                    while prefix_start > 0 && !lower.is_char_boundary(prefix_start) {
                        prefix_start -= 1;
                    }
                    let prefix_slice = &lower[prefix_start..marker_start];
                    if has_token_or_context_qualifier(prefix_slice) {
                        return Some(num);
                    }
                }
            }
            search_from = after_idx;
        }
    }
    None
}

fn find_number_before_maximum(lower: &str, min: u64, max: u64) -> Option<u64> {
    let mut search_from = 0usize;
    while let Some(rel_idx) = lower[search_from..].find('>') {
        let after_idx = search_from + rel_idx + 1;
        if let Some((num, consumed)) = parse_number_at_start(&lower[after_idx..]) {
            let tail = lower[after_idx + consumed..].trim_start();
            if tail.starts_with("maximum") && (min..=max).contains(&num) {
                return Some(num);
            }
        }
        search_from = after_idx;
    }
    None
}

/// Incremental HTTP/1.1 chunked transfer-encoding decoder implementing `Read`.
pub struct ChunkedDecoder<R> {
    reader: R,
    remaining_in_chunk: usize,
    done: bool,
    need_crlf: bool,
}

impl<R: BufRead> ChunkedDecoder<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            remaining_in_chunk: 0,
            done: false,
            need_crlf: false,
        }
    }
}

impl<R: BufRead> Read for ChunkedDecoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.remaining_in_chunk > 0 {
                let to_read = buf.len().min(self.remaining_in_chunk);
                let n = self.reader.read(&mut buf[..to_read])?;
                if n == 0 {
                    self.done = true;
                    return Ok(0);
                }
                self.remaining_in_chunk -= n;
                if self.remaining_in_chunk == 0 {
                    self.need_crlf = true;
                }
                return Ok(n);
            }

            if self.need_crlf {
                let mut crlf = [0u8; 2];
                self.reader.read_exact(&mut crlf)?;
                if crlf != *b"\r\n" {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid chunk terminator",
                    ));
                }
                self.need_crlf = false;
            }

            let size_line =
                read_bounded_line(&mut self.reader, MAX_CHUNK_LINE_BYTES, "chunk size line")?;
            if size_line.is_empty() {
                self.done = true;
                return Ok(0);
            }
            let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
            let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad chunk size: {e}"))
            })?;
            if chunk_size == 0 {
                loop {
                    let trailer = read_bounded_line(
                        &mut self.reader,
                        MAX_CHUNK_LINE_BYTES,
                        "chunk trailer line",
                    )?;
                    if trailer.is_empty() || trailer.trim().is_empty() {
                        break;
                    }
                }
                self.done = true;
                return Ok(0);
            }
            self.remaining_in_chunk = chunk_size;
        }
    }
}

/// Result of peeking the initial SSE event(s) of a `200 text/event-stream` upstream response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SsePeekOutcome {
    /// An early `response.failed` / `error` SSE event reported context-length overflow.
    /// Carries the raw matching SSE event bytes for error parsing and dynamic limit learning.
    OverflowDetected(Vec<u8>),
    /// Normal stream; flush `buffered` bytes and continue zero-buffer streaming.
    Forward(Vec<u8>),
}

/// Peeks initial SSE event(s) up to `max_bytes` before any bytes are written to the client.
///
/// If an early `response.failed` or `error` event reports context-length / token-limit overflow,
/// returns `SsePeekOutcome::OverflowDetected` so the proxy can abort the stream and retry once.
/// As soon as a non-lifecycle content event arrives, returns `SsePeekOutcome::Forward(buffered)`
/// immediately so streaming continues without further buffering.
pub fn peek_sse_for_overflow<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> io::Result<SsePeekOutcome> {
    let mut buffered = Vec::new();
    let mut events_seen = 0usize;

    while events_seen < MAX_SSE_PEEK_EVENTS && buffered.len() < max_bytes {
        let event_start = buffered.len();
        let mut saw_any_line = false;

        loop {
            if buffered.len() >= max_bytes {
                break;
            }
            let remaining_budget = max_bytes - buffered.len();
            let mut line = Vec::new();
            let n = reader
                .by_ref()
                .take(remaining_budget as u64)
                .read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            saw_any_line = true;
            buffered.extend_from_slice(&line);
            if line == b"\n" || line == b"\r\n" {
                break;
            }
        }

        if !saw_any_line {
            break;
        }
        events_seen += 1;

        let event_slice = &buffered[event_start..];
        if is_sse_overflow_event(event_slice) {
            return Ok(SsePeekOutcome::OverflowDetected(event_slice.to_vec()));
        }
        if !is_sse_preamble_event(event_slice) {
            break;
        }
    }

    Ok(SsePeekOutcome::Forward(buffered))
}

/// Flushes response headers + peeked SSE bytes, then streams the rest of `remaining` zero-buffer.
pub fn stream_sse_after_peek<R: Read>(
    client: &mut TcpStream,
    head: &HttpResponseHead,
    buffered: &[u8],
    remaining: &mut R,
) -> io::Result<()> {
    let use_chunked = head.is_chunked();
    write_streaming_response_head(client, head, use_chunked)?;

    if !buffered.is_empty() {
        write_stream_slice(client, buffered, use_chunked)?;
    }

    let mut limit = if !use_chunked {
        head.content_length()
            .map(|total| total.saturating_sub(buffered.len()))
    } else {
        None
    };

    let mut buf = [0u8; 8192];
    loop {
        let max_read = match limit {
            Some(0) => break,
            Some(r) => buf.len().min(r),
            None => buf.len(),
        };
        let n = remaining.read(&mut buf[..max_read])?;
        if n == 0 {
            break;
        }
        if let Some(r) = limit.as_mut() {
            *r -= n;
        }
        write_stream_slice(client, &buf[..n], use_chunked)?;
    }

    if use_chunked {
        client.write_all(b"0\r\n\r\n")?;
        client.flush()?;
    }
    Ok(())
}

fn write_stream_slice(client: &mut TcpStream, data: &[u8], use_chunked: bool) -> io::Result<()> {
    if use_chunked {
        client.write_all(format!("{:x}\r\n", data.len()).as_bytes())?;
        client.write_all(data)?;
        client.write_all(b"\r\n")?;
    } else {
        client.write_all(data)?;
    }
    client.flush()
}

fn is_sse_overflow_event(event_bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(event_bytes);
    let mut event_name: Option<&str> = None;
    let mut data_joined = String::new();

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(rest) = line.strip_prefix("event:") {
            event_name = Some(rest.trim());
        } else if let Some(rest) = line.strip_prefix("data:") {
            if !data_joined.is_empty() {
                data_joined.push('\n');
            }
            data_joined.push_str(rest.trim());
        }
    }

    let is_failure_event = matches!(event_name, Some("response.failed" | "error"))
        || serde_json::from_str::<serde_json::Value>(&data_joined)
            .ok()
            .is_some_and(|v| {
                matches!(
                    v.get("type").and_then(|t| t.as_str()),
                    Some("response.failed" | "error")
                ) || v.get("error").is_some()
            });

    is_failure_event && is_overflow_message(event_bytes)
}

fn is_sse_preamble_event(event_bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(event_bytes);
    let mut event_name: Option<&str> = None;
    let mut data_joined = String::new();
    let mut has_non_comment = false;

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        has_non_comment = true;
        if let Some(rest) = line.strip_prefix("event:") {
            event_name = Some(rest.trim());
        } else if let Some(rest) = line.strip_prefix("data:") {
            if !data_joined.is_empty() {
                data_joined.push('\n');
            }
            data_joined.push_str(rest.trim());
        }
    }

    if !has_non_comment {
        return true;
    }

    if matches!(
        event_name,
        Some("response.created" | "response.in_progress")
    ) {
        return true;
    }

    serde_json::from_str::<serde_json::Value>(&data_joined)
        .ok()
        .is_some_and(|v| {
            matches!(
                v.get("type").and_then(|t| t.as_str()),
                Some("response.created" | "response.in_progress")
            )
        })
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    label: &str,
) -> io::Result<String> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)?;
    if n > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{label} exceeds {max_bytes} bytes"),
        ));
    }
    String::from_utf8(buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("invalid {label}: {e}")))
}

fn read_headers<R: BufRead>(reader: &mut R) -> io::Result<Vec<(String, String)>> {
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            headers.push((name.trim().to_owned(), value.trim().to_owned()));
        }
    }
    Ok(headers)
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("bad chunk size: {e}"))
        })?;
        if chunk_size == 0 {
            // Drain trailing headers until empty line.
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 || trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "chunked body exceeds size limit",
            ));
        }
        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader.read_exact(&mut out[start..])?;
        // Consume CRLF after chunk data.
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
    }
    Ok(out)
}

fn stream_chunked_body<R: BufRead>(reader: &mut R, client: &mut TcpStream) -> io::Result<()> {
    let mut buf = [0u8; 8192];
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        let size_hex = size_line.trim().split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidData, format!("bad chunk size: {e}"))
        })?;
        if chunk_size == 0 {
            client.write_all(b"0\r\n\r\n")?;
            client.flush()?;
            // Drain trailing headers.
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 || trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        client.write_all(format!("{chunk_size:x}\r\n").as_bytes())?;
        let mut remaining = chunk_size;
        while remaining > 0 {
            let to_read = remaining.min(buf.len());
            reader.read_exact(&mut buf[..to_read])?;
            client.write_all(&buf[..to_read])?;
            remaining -= to_read;
        }
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        client.write_all(b"\r\n")?;
        client.flush()?;
    }
    Ok(())
}

fn collect_connection_header_tokens(headers: &[(String, String)]) -> Vec<String> {
    let mut tokens = Vec::new();
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("connection") {
            for part in v.split(',') {
                let t = part.trim().to_ascii_lowercase();
                if !t.is_empty() {
                    tokens.push(t);
                }
            }
        }
    }
    tokens
}

fn is_hop_by_hop(name: &str, extra_connection_tokens: &[String]) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
    ) || extra_connection_tokens.iter().any(|t| t == &lower)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        (client, server)
    }

    #[test]
    fn write_upstream_request_strips_expect_header() {
        let (mut writer, mut reader) = tcp_pair();
        let upstream = UpstreamUrl::parse("http://127.0.0.1:8080").unwrap();
        let req = HttpRequest {
            method: "POST".to_owned(),
            target: "/v1/chat".to_owned(),
            version: "HTTP/1.1".to_owned(),
            headers: vec![
                ("Host".to_owned(), "localhost:4000".to_owned()),
                ("Expect".to_owned(), "100-continue".to_owned()),
                ("expect".to_owned(), "100-continue".to_owned()),
                ("X-Custom".to_owned(), "ok".to_owned()),
            ],
            body: b"hello".to_vec(),
        };

        let reader_handle = thread::spawn(move || {
            let mut out = String::new();
            reader.read_to_string(&mut out).unwrap();
            out
        });

        write_upstream_request(&mut writer, &upstream, &req, &req.body).unwrap();
        drop(writer);

        let raw = reader_handle.join().unwrap();
        assert!(!raw.to_ascii_lowercase().contains("expect:"));
        assert!(raw.contains("X-Custom: ok\r\n"));
        assert!(raw.ends_with("\r\n\r\nhello"));
    }

    #[test]
    fn stream_chunked_body_copies_large_chunk_in_slices() {
        let (mut writer, reader) = tcp_pair();
        let payload: Vec<u8> = (0..(32 * 1024 + 123)).map(|i| (i % 251) as u8).collect();
        let mut wire = format!("{:x}\r\n", payload.len()).into_bytes();
        wire.extend_from_slice(&payload);
        wire.extend_from_slice(b"\r\n0\r\n\r\n");

        let reader_handle = thread::spawn(move || {
            let mut buf_reader = BufReader::new(reader);
            read_chunked_body(&mut buf_reader, payload.len() + 1024).unwrap()
        });

        let mut cursor = io::Cursor::new(wire);
        stream_chunked_body(&mut cursor, &mut writer).unwrap();
        drop(writer);

        let received = reader_handle.join().unwrap();
        assert_eq!(received.len(), 32 * 1024 + 123);
        assert!(
            received
                .iter()
                .enumerate()
                .all(|(i, &b)| b == (i % 251) as u8)
        );
    }

    #[test]
    fn stream_response_to_client_strips_content_length_when_chunked() {
        let (mut upstream_writer, upstream_reader) = tcp_pair();
        let (mut client_writer, mut client_reader) = tcp_pair();

        upstream_writer
            .write_all(b"5\r\nhello\r\n0\r\n\r\n")
            .unwrap();
        drop(upstream_writer);

        let head = HttpResponseHead {
            version: "HTTP/1.1".to_owned(),
            status_code: 200,
            reason: "OK".to_owned(),
            headers: vec![
                ("Transfer-Encoding".to_owned(), "chunked".to_owned()),
                ("Content-Length".to_owned(), "999".to_owned()),
                ("Content-Type".to_owned(), "text/plain".to_owned()),
            ],
        };

        let reader_handle = thread::spawn(move || {
            let mut out = Vec::new();
            client_reader.read_to_end(&mut out).unwrap();
            out
        });

        let mut upstream_buf = BufReader::new(upstream_reader);
        stream_response_to_client(&mut client_writer, &head, &mut upstream_buf, false).unwrap();
        drop(client_writer);

        let raw = String::from_utf8(reader_handle.join().unwrap()).unwrap();
        let (head_part, body_part) = raw.split_once("\r\n\r\n").unwrap();
        assert!(!head_part.to_ascii_lowercase().contains("content-length:"));
        assert!(head_part.contains("Transfer-Encoding: chunked\r\n"));
        assert!(head_part.contains("Content-Type: text/plain\r\n"));
        assert_eq!(body_part, "5\r\nhello\r\n0\r\n\r\n");
    }

    #[test]
    fn peek_sse_for_overflow_bounds_oversized_line_without_newline() {
        let oversized = vec![b'a'; 1024];
        let mut reader = BufReader::new(io::Cursor::new(oversized));
        let outcome = peek_sse_for_overflow(&mut reader, 64).unwrap();
        match outcome {
            SsePeekOutcome::Forward(buf) => assert_eq!(buf.len(), 64),
            SsePeekOutcome::OverflowDetected(_) => panic!("expected Forward"),
        }
    }

    #[test]
    fn chunked_decoder_rejects_non_crlf_terminator() {
        let wire = b"5\r\nhelloXX0\r\n\r\n";
        let mut decoder = ChunkedDecoder::new(BufReader::new(io::Cursor::new(&wire[..])));
        let mut out = Vec::new();
        let err = decoder.read_to_end(&mut out).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("invalid chunk terminator"));
    }

    #[test]
    fn chunked_decoder_rejects_oversized_header_line() {
        let mut wire = vec![b'0'; MAX_CHUNK_LINE_BYTES + 16];
        wire.extend_from_slice(b"\r\n");
        let mut decoder = ChunkedDecoder::new(BufReader::new(io::Cursor::new(wire)));
        let mut out = Vec::new();
        let err = decoder.read_to_end(&mut out).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("chunk size line"));
    }

    #[test]
    fn stream_sse_after_peek_stops_at_content_length_without_eof() {
        let (mut upstream_writer, upstream_reader) = tcp_pair();
        let (mut client_writer, mut client_reader) = tcp_pair();

        let head = HttpResponseHead {
            version: "HTTP/1.1".to_owned(),
            status_code: 200,
            reason: "OK".to_owned(),
            headers: vec![
                ("Content-Type".to_owned(), "text/event-stream".to_owned()),
                ("Content-Length".to_owned(), "11".to_owned()),
            ],
        };

        let buffered = b"data:";
        // Write the remaining 6 bytes and deliberately keep upstream_writer open (no EOF).
        upstream_writer.write_all(b" hello").unwrap();
        upstream_writer.flush().unwrap();

        let reader_handle = thread::spawn(move || {
            let mut out = Vec::new();
            client_reader.read_to_end(&mut out).unwrap();
            out
        });

        let mut upstream_buf = BufReader::new(upstream_reader);
        stream_sse_after_peek(&mut client_writer, &head, buffered, &mut upstream_buf).unwrap();
        drop(client_writer);
        drop(upstream_writer);

        let raw = String::from_utf8(reader_handle.join().unwrap()).unwrap();
        let (_, body_part) = raw.split_once("\r\n\r\n").unwrap();
        assert_eq!(body_part, "data: hello");
    }

    #[test]
    fn parse_overflow_context_window_extracts_common_provider_formats() {
        let llama_cpp = br#"request exceeds the context window: prompt (79021 tokens) leaves no room to answer in the context (65536); requests are never truncated"#;
        assert_eq!(parse_overflow_context_window(llama_cpp), Some(65_536));

        let openai = br#"{"error":{"message":"This model's maximum context length is 65536 tokens. However, your messages resulted in 79021 tokens."}}"#;
        assert_eq!(parse_overflow_context_window(openai), Some(65_536));

        let openai_commas = br#"This model's maximum context length: 128,000 tokens."#;
        assert_eq!(parse_overflow_context_window(openai_commas), Some(128_000));

        let snake_case = br#"{"error":"max_context_length: 32768 exceeded"}"#;
        assert_eq!(parse_overflow_context_window(snake_case), Some(32_768));

        let anthropic = br#"prompt is too long: 210000 tokens > 200000 maximum"#;
        assert_eq!(parse_overflow_context_window(anthropic), Some(200_000));

        let context_window_of = br#"Exceeds context window of 65,536 tokens"#;
        assert_eq!(
            parse_overflow_context_window(context_window_of),
            Some(65_536)
        );

        let context_size = br#"context size (16384) is too small"#;
        assert_eq!(parse_overflow_context_window(context_size), Some(16_384));

        let context_window_paren = br#"context window (49152) exceeded"#;
        assert_eq!(
            parse_overflow_context_window(context_window_paren),
            Some(49_152)
        );

        let exceeds_max = br#"Input exceeds the maximum number of tokens (8192)"#;
        assert_eq!(parse_overflow_context_window(exceeds_max), Some(8_192));

        let limit_of = br#"Token limit of 100000 exceeded"#;
        assert_eq!(parse_overflow_context_window(limit_of), Some(100_000));

        let max_of = br#"maximum of 64000 tokens allowed"#;
        assert_eq!(parse_overflow_context_window(max_of), Some(64_000));

        // Out-of-range or non-matching strings return None.
        assert_eq!(parse_overflow_context_window(b"context (512)"), None);
        assert_eq!(parse_overflow_context_window(b"context (50000000)"), None);
        assert_eq!(
            parse_overflow_context_window(b"internal server error"),
            None
        );

        // Gemini and llama.cpp n_ctx formats.
        let gemini = br#"The input token count (120000) exceeds the maximum number of tokens allowed (1048576)."#;
        assert_eq!(parse_overflow_context_window(gemini), Some(1_048_576));
        assert!(is_overflow_message(gemini));

        let n_ctx = br#"request exceeds n_ctx=32768"#;
        assert_eq!(parse_overflow_context_window(n_ctx), Some(32_768));
        assert!(is_overflow_message(n_ctx));
    }

    #[test]
    fn non_token_400_errors_are_not_overflow_or_learned() {
        let non_token_cases: &[&[u8]] = &[
            br#"{"error":{"message":"tools.0.description exceeds the maximum of 2048 characters"}}"#,
            br#"{"error":{"message":"payload exceeds the maximum of 4096 bytes"}}"#,
            br#"{"error":{"message":"array exceeds the maximum of 128 items"}}"#,
            br#"{"error":{"message":"limit of 64 tools exceeded"}}"#,
            br#"{"error":{"message":"limit of 4096 characters reached"}}"#,
            br#"{"error":{"message":"maximum of 2048 bytes allowed"}}"#,
            br#"{"error":{"message":"tools.0.description for token helper exceeds the maximum of 2048 characters"}}"#,
            br#"{"error":{"message":"max_tokens exceeds the maximum of 4096"}}"#,
            br#"{"error":{"message":"max_output_tokens: 8192 exceeds the limit of 4096"}}"#,
            br#"{"error":{"message":"max_completion_tokens must be <= 4096 (limit of 4096 tokens)"}}"#,
            br#"{"error":{"message":"max tokens: 4096 exceeded for completion output"}}"#,
        ];

        for &case in non_token_cases {
            let text = String::from_utf8_lossy(case);
            assert_eq!(
                parse_overflow_context_window(case),
                None,
                "expected None for non-overflow error: {text}"
            );
            assert!(
                !is_overflow_message(case),
                "expected is_overflow_message=false for non-overflow error: {text}"
            );
            assert!(
                !is_overflow_error(400, case),
                "expected is_overflow_error=false for non-overflow 400: {text}"
            );
        }
    }

    #[test]
    fn parse_overflow_prompt_tokens_extracts_common_provider_formats() {
        let llama_cpp = br#"request exceeds the context window: prompt (79021 tokens) leaves no room to answer in the context (65536); requests are never truncated"#;
        assert_eq!(parse_overflow_prompt_tokens(llama_cpp), Some(79_021));

        let openai = br#"This model's maximum context length is 65536 tokens. However, your messages resulted in 79021 tokens."#;
        assert_eq!(parse_overflow_prompt_tokens(openai), Some(79_021));

        let anthropic = br#"prompt is too long: 210000 tokens > 200000 maximum"#;
        assert_eq!(parse_overflow_prompt_tokens(anthropic), Some(210_000));

        let prompt_is = br#"prompt is 98,765 tokens which is too big"#;
        assert_eq!(parse_overflow_prompt_tokens(prompt_is), Some(98_765));

        let input_has = br#"input has 55000 tokens"#;
        assert_eq!(parse_overflow_prompt_tokens(input_has), Some(55_000));

        assert_eq!(parse_overflow_prompt_tokens(b"internal server error"), None);
        assert_eq!(parse_overflow_prompt_tokens(b"prompt (abc tokens)"), None);
    }

    #[test]
    fn is_overflow_error_accepts_500_when_message_matches() {
        let body = br#"request exceeds the context window: prompt (79021 tokens) leaves no room to answer in the context (65536)"#;
        assert!(is_overflow_error(500, body));
        assert!(is_overflow_error(400, body));
        assert!(is_overflow_error(413, body));
        assert!(is_overflow_error(422, body));
        assert!(!is_overflow_error(500, b"internal server error"));
        assert!(!is_overflow_error(502, body));
    }

    #[test]
    fn generic_marker_prefix_slice_handles_multibyte_utf8_boundary() {
        for pad in 0..4 {
            // Emoji (4 bytes) straddling marker_start - 32 with qualifier inside window.
            let msg_limit = format!(
                "{}{} token limit of 32768 exceeded",
                "🚀".repeat(10),
                "a".repeat(pad)
            );
            assert_eq!(
                parse_overflow_context_window(msg_limit.as_bytes()),
                Some(32_768)
            );

            // CJK (3 bytes) straddling marker_start - 32 with qualifier inside window.
            let msg_max = format!(
                "{}{} context maximum of 32768 exceeded",
                "你".repeat(12),
                "a".repeat(pad)
            );
            assert_eq!(
                parse_overflow_context_window(msg_max.as_bytes()),
                Some(32_768)
            );

            // CJK straddling marker_start - 32 with qualifier outside the 32-byte window.
            let msg_far = format!(
                "token {}{} limit of 32768 exceeded",
                "a".repeat(pad),
                "你".repeat(12)
            );
            assert_eq!(parse_overflow_context_window(msg_far.as_bytes()), None);
        }

        let with_tokens_tail = format!("{} limit of 32768 tokens", "你".repeat(12));
        assert_eq!(
            parse_overflow_context_window(with_tokens_tail.as_bytes()),
            Some(32_768)
        );
    }

    #[test]
    fn max_tokens_exceeded_is_overflow_while_output_limits_are_not() {
        assert!(is_overflow_message(br#"{"error":"max_tokens_exceeded"}"#));
        assert!(is_overflow_error(
            400,
            br#"{"error":"max_tokens_exceeded"}"#
        ));
        assert!(!is_overflow_message(
            br#"{"error":{"message":"max_tokens: 8192 > 4096"}}"#
        ));
        assert!(!is_overflow_message(
            br#"{"error":{"message":"max_tokens must be <= 4096"}}"#
        ));
        assert!(!is_overflow_message(
            br#"{"error":{"message":"max_tokens_exceeded: max_tokens must be <= 4096"}}"#
        ));
    }
}
