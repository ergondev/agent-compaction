//! Linear-time secret redaction applied unconditionally before outbound HTTP scorer POSTs.

use std::sync::LazyLock;

use regex::{Captures, Regex};
use serde_json::{Map, Value};

use super::{ScoreCandidate, ScoreRequest};

static PEM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)-----BEGIN [A-Z ]+-----.*?(?:-----END [A-Z ]+-----|$)")
        .expect("valid PEM redaction regex")
});

static HIGH_ENTROPY_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)^(\s*[\w.-]+:\s*)[A-Za-z0-9+/=]{41,}\s*$")
        .expect("valid high-entropy header regex")
});

static URL_CREDENTIALS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(://[^/\s:@]+:)[^@\s]+@").expect("valid URL credentials regex"));

static AUTH_BASIC_DIGEST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(Authorization:\s*(?:Basic|Digest)\s+)\S+")
        .expect("valid basic/digest auth regex")
});

static COOKIE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b((?:Set-)?Cookie:\s*)[^\r\n]*").expect("valid cookie header regex")
});

static CLI_PASSWORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(--password(?:=|\s+))(?:"[^"]*"|'[^']*'|\S+)"#)
        .expect("valid CLI --password regex")
});

static DB_CLI_PASS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(\b(?:mysql|mysqldump|psql)\b[^\n|;&]*?\s-p)\S+")
        .expect("valid db CLI -p regex")
});

static CURL_USER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(\bcurl\b[^\n]*?\s(?:-u\s*|--user[= ]))\S+").expect("valid curl user regex")
});

static PROVIDER_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\b(?:sk_live_|sk_test_|rk_|xox[bp]-|glpat-|npm_|hf_)[A-Za-z0-9_-]{8,}|\bAIza[A-Za-z0-9_-]{30,}",
    )
    .expect("valid provider prefix regex")
});

static GENERIC_ASSIGN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\b([A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD)[A-Z0-9_.-]*\s*[=:]\s*)(?:"[^"]*"|'[^']*'|\S+)"#,
    )
    .expect("valid generic secret assignment regex")
});

static BEARER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+").expect("valid bearer token regex")
});

static JWT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")
        .expect("valid JWT regex")
});

static SK_KEY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bsk-[A-Za-z0-9_-]{16,}").expect("valid sk- key regex"));

static GITHUB_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:ghp_|gho_|ghs_|ghu_|ghr_)[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}")
        .expect("valid GitHub token regex")
});

static AWS_KEY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b").expect("valid AWS key regex"));

/// Redacts secrets, tokens, passwords, private keys, and credentials from `input`.
///
/// Uses Rust's linear-time `regex` crate to prevent catastrophic backtracking on untrusted input.
/// PEM blocks are replaced with `[REDACTED PEM]` while preserving the original line count.
pub fn redact_secrets(input: &str) -> String {
    let s = PEM_RE.replace_all(input, |caps: &Captures<'_>| {
        let newlines = caps[0].bytes().filter(|&b| b == b'\n').count();
        if newlines == 0 {
            "[REDACTED PEM]".to_owned()
        } else {
            let mut out = String::with_capacity("[REDACTED PEM]".len() + newlines);
            out.push_str("[REDACTED PEM]");
            for _ in 0..newlines {
                out.push('\n');
            }
            out
        }
    });
    let s = HIGH_ENTROPY_HEADER_RE.replace_all(&s, "${1}[REDACTED]");
    let s = URL_CREDENTIALS_RE.replace_all(&s, "${1}[REDACTED]@");
    let s = AUTH_BASIC_DIGEST_RE.replace_all(&s, "${1}[REDACTED]");
    let s = COOKIE_RE.replace_all(&s, "${1}[REDACTED]");
    let s = CLI_PASSWORD_RE.replace_all(&s, "${1}[REDACTED]");
    let s = DB_CLI_PASS_RE.replace_all(&s, "${1}[REDACTED]");
    let s = CURL_USER_RE.replace_all(&s, "${1}[REDACTED]");
    let s = PROVIDER_PREFIX_RE.replace_all(&s, "[REDACTED]");
    let s = GENERIC_ASSIGN_RE.replace_all(&s, "${1}[REDACTED]");
    let s = BEARER_RE.replace_all(&s, "Bearer [REDACTED]");
    let s = JWT_RE.replace_all(&s, "[REDACTED JWT]");
    let s = SK_KEY_RE.replace_all(&s, "[REDACTED]");
    let s = GITHUB_TOKEN_RE.replace_all(&s, "[REDACTED]");
    let s = AWS_KEY_RE.replace_all(&s, "[REDACTED]");
    s.into_owned()
}

/// Recursively redacts all string values within a `serde_json::Value`.
pub fn redact_json_value(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(redact_secrets(s)),
        Value::Array(items) => Value::Array(items.iter().map(redact_json_value).collect()),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, val) in map {
                out.insert(k.clone(), redact_json_value(val));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Returns a copy of `req` with secrets redacted from `goal` and every `candidate.preview`.
pub fn redact_score_request(req: &ScoreRequest) -> ScoreRequest {
    ScoreRequest {
        goal: redact_secrets(&req.goal),
        candidates: req
            .candidates
            .iter()
            .map(|c| ScoreCandidate {
                id: c.id.clone(),
                content_key: c.content_key,
                preview: redact_secrets(&c.preview),
                tokens: c.tokens,
                role: c.role.clone(),
                is_mutating: c.is_mutating,
                has_error: c.has_error,
                position_ratio: c.position_ratio,
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn redacts_passwords_and_api_key_assignments() {
        let input = r#"PASSWORD=super-secret-pass API_KEY="my-secret-value" db_passwd='p@ss' token: abc123xyz"#;
        let out = redact_secrets(input);
        assert!(!out.contains("super-secret-pass"));
        assert!(!out.contains("my-secret-value"));
        assert!(!out.contains("p@ss"));
        assert!(!out.contains("abc123xyz"));
        assert!(out.contains("PASSWORD=[REDACTED]"));
        assert!(out.contains("API_KEY=[REDACTED]"));
        assert!(out.contains("db_passwd=[REDACTED]"));
        assert!(out.contains("token: [REDACTED]"));
    }

    #[test]
    fn redacts_bearer_basic_digest_and_cookies() {
        let input = "Authorization: Bearer tok_1234567890abcdef\n\
                     Authorization: Basic dXNlcjpwYXNz\n\
                     Authorization: Digest username=\"admin\"\n\
                     Cookie: session=abc123; theme=dark\n\
                     Set-Cookie: sid=xyz789; HttpOnly";
        let out = redact_secrets(input);
        assert!(!out.contains("tok_1234567890abcdef"));
        assert!(!out.contains("dXNlcjpwYXNz"));
        assert!(!out.contains("username=\"admin\""));
        assert!(!out.contains("session=abc123"));
        assert!(!out.contains("sid=xyz789"));
        assert!(out.contains("Bearer [REDACTED]"));
        assert!(out.contains("Authorization: Basic [REDACTED]"));
        assert!(out.contains("Authorization: Digest [REDACTED]"));
        assert!(out.contains("Cookie: [REDACTED]"));
        assert!(out.contains("Set-Cookie: [REDACTED]"));
    }

    #[test]
    fn redacts_provider_keys_github_aws_and_jwts() {
        let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let input = format!(
            "sk-1234567890abcdefghij \
             sk_live_abcdefgh12345 \
             sk_test_abcdefgh12345 \
             rk_abcdefgh12345 \
             xoxb-1234567890 \
             glpat-1234567890 \
             npm_1234567890 \
             hf_1234567890 \
             AIzaSyA123456789012345678901234567890 \
             ghp_1234567890abcdefghij123456 \
             github_pat_1234567890abcdefghij123456 \
             AKIAIOSFODNN7EXAMPLE \
             ASIAIOSFODNN7EXAMPLE \
             {jwt}"
        );
        let out = redact_secrets(&input);
        assert!(!out.contains("sk-1234567890abcdefghij"));
        assert!(!out.contains("sk_live_abcdefgh12345"));
        assert!(!out.contains("sk_test_abcdefgh12345"));
        assert!(!out.contains("rk_abcdefgh12345"));
        assert!(!out.contains("xoxb-1234567890"));
        assert!(!out.contains("glpat-1234567890"));
        assert!(!out.contains("npm_1234567890"));
        assert!(!out.contains("hf_1234567890"));
        assert!(!out.contains("AIzaSyA123456789012345678901234567890"));
        assert!(!out.contains("ghp_1234567890abcdefghij123456"));
        assert!(!out.contains("github_pat_1234567890abcdefghij123456"));
        assert!(!out.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!out.contains("ASIAIOSFODNN7EXAMPLE"));
        assert!(!out.contains("dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"));
        assert!(out.contains("[REDACTED JWT]"));
    }

    #[test]
    fn redacts_url_userinfo_cli_flags_and_high_entropy_headers() {
        let input = "https://alice:hunter2@db.example.com/app\n\
                     app --password=\"s3cr3t!\"\n\
                     mysql -u root -pmysqlpass db\n\
                     curl -u admin:curlpass https://example.com\n\
                     X-Custom-Auth: QWxhZGRpbjpvcGVuIHNlc2FtZSBhYmNkZWZnaGlqa2xtbm9wcXJzdA==";
        let out = redact_secrets(input);
        assert!(!out.contains("hunter2"));
        assert!(!out.contains("s3cr3t!"));
        assert!(!out.contains("mysqlpass"));
        assert!(!out.contains("curlpass"));
        assert!(!out.contains("QWxhZGRpbjpvcGVuIHNlc2FtZSBhYmNkZWZnaGlqa2xtbm9wcXJzdA=="));
        assert!(out.contains("https://alice:[REDACTED]@db.example.com/app"));
        assert!(out.contains("--password=[REDACTED]"));
        assert!(out.contains("-p[REDACTED]"));
        assert!(out.contains("-u [REDACTED]"));
        assert!(out.contains("X-Custom-Auth: [REDACTED]"));
    }

    #[test]
    fn redacts_pem_blocks_preserving_line_count() {
        let pem =
            "before\n-----BEGIN PRIVATE KEY-----\nline1\nline2\n-----END PRIVATE KEY-----\nafter";
        let out = redact_secrets(pem);
        assert!(!out.contains("line1"));
        assert!(!out.contains("line2"));
        assert!(out.contains("[REDACTED PEM]"));
        assert_eq!(out.lines().count(), pem.lines().count());

        let unclosed = "-----BEGIN RSA PRIVATE KEY-----\nsecretline1\nsecretline2";
        let out_unclosed = redact_secrets(unclosed);
        assert!(!out_unclosed.contains("secretline1"));
        assert!(out_unclosed.contains("[REDACTED PEM]"));
        assert_eq!(
            out_unclosed.bytes().filter(|&b| b == b'\n').count(),
            unclosed.bytes().filter(|&b| b == b'\n').count()
        );
    }

    #[test]
    fn redacts_score_request_goal_and_candidate_previews() {
        let req = ScoreRequest {
            goal: "debug PASSWORD=top-secret-goal".to_owned(),
            candidates: vec![ScoreCandidate {
                id: "g0".to_owned(),
                content_key: 42,
                preview: "used sk-1234567890abcdefghij and ghp_1234567890abcdefghij123456"
                    .to_owned(),
                tokens: 100,
                role: "assistant".to_owned(),
                is_mutating: true,
                has_error: false,
                position_ratio: 0.5,
            }],
        };
        let redacted = redact_score_request(&req);
        assert!(!redacted.goal.contains("top-secret-goal"));
        assert!(redacted.goal.contains("PASSWORD=[REDACTED]"));
        assert!(
            !redacted.candidates[0]
                .preview
                .contains("sk-1234567890abcdefghij")
        );
        assert!(
            !redacted.candidates[0]
                .preview
                .contains("ghp_1234567890abcdefghij123456")
        );
        assert!(redacted.candidates[0].preview.contains("[REDACTED]"));
        assert_eq!(redacted.candidates[0].id, "g0");
        assert_eq!(redacted.candidates[0].content_key, 42);
    }

    #[test]
    fn redacts_nested_json_values() {
        let val = json!({
            "goal": "Bearer tok_1234567890abcdef",
            "blocks": [{"text": "AWS=AKIAIOSFODNN7EXAMPLE"}],
            "count": 3,
            "ok": true
        });
        let out = redact_json_value(&val);
        assert_eq!(out["goal"], "Bearer [REDACTED]");
        assert_eq!(out["blocks"][0]["text"], "AWS=[REDACTED]");
        assert_eq!(out["count"], 3);
        assert_eq!(out["ok"], true);
    }
}
