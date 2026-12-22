use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

/// Default maximum request body size eligible for JSON inspection/compaction (64 MiB).
pub const DEFAULT_MAX_COMPACT_BYTES: usize = 64 * 1024 * 1024;

/// Maximum error response body size buffered when checking for upstream overflow errors (1 MiB).
pub const MAX_OVERFLOW_ERROR_BODY_BYTES: usize = 1024 * 1024;

/// Parsed HTTP upstream base URL (`http://host[:port][/base_path]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamUrl {
    pub host: String,
    pub port: u16,
    pub base_path: String,
    pub host_header: String,
}

impl UpstreamUrl {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let rest = if let Some(stripped) = trimmed.strip_prefix("http://") {
            stripped
        } else if trimmed.starts_with("https://") {
            return Err("https:// upstream is not supported by the built-in loopback HTTP proxy; use an http:// upstream or local TLS terminator".to_owned());
        } else {
            return Err(format!(
                "invalid upstream URL '{raw}': expected http://host[:port][/path]"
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
                80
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
            (authority.to_owned(), 80, authority.to_owned())
        };

        let base_path = path_part.trim_end_matches('/').to_owned();
        Ok(Self {
            host,
            port,
            base_path,
            host_header,
        })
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

/// Writes an HTTP/1.1 request to an upstream `TcpStream`, stripping hop-by-hop headers.
pub fn write_upstream_request(
    stream: &mut TcpStream,
    upstream: &UpstreamUrl,
    req: &HttpRequest,
    body: &[u8],
) -> io::Result<()> {
    let target = upstream.join_target(&req.target);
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
pub fn stream_response_to_client(
    client: &mut TcpStream,
    head: &HttpResponseHead,
    upstream_reader: &mut BufReader<TcpStream>,
    skip_body: bool,
) -> io::Result<()> {
    let extra_hop = collect_connection_header_tokens(&head.headers);
    let upstream_chunked = head.is_chunked();

    let mut out = format!("{} {} {}\r\n", head.version, head.status_code, head.reason);
    for (name, value) in &head.headers {
        if is_hop_by_hop(name, &extra_hop)
            || (upstream_chunked && name.eq_ignore_ascii_case("content-length"))
        {
            continue;
        }
        out.push_str(name);
        out.push_str(": ");
        out.push_str(value);
        out.push_str("\r\n");
    }
    if upstream_chunked {
        out.push_str("Transfer-Encoding: chunked\r\n");
    }
    out.push_str("Connection: close\r\n\r\n");

    client.write_all(out.as_bytes())?;
    client.flush()?;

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

/// Detects standard provider context-length-exceeded / overflow error responses (400/413/422).
pub fn is_overflow_error(status_code: u16, body: &[u8]) -> bool {
    if !matches!(status_code, 400 | 413 | 422) {
        return false;
    }
    let lower = String::from_utf8_lossy(body).to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "context_length_exceeded",
        "context length exceeded",
        "maximum context length",
        "prompt is too long",
        "input is too long",
        "too many tokens",
        "token limit",
        "exceeds the maximum number of tokens",
        "exceeds the maximum",
        "request too large",
        "context window",
        "max_tokens_exceeded",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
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
}
