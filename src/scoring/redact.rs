//! Linear-time secret redaction applied unconditionally before outbound HTTP scorer POSTs.

use std::fmt;
use std::io::{self, Cursor};
use std::sync::LazyLock;

use regex::{Captures, Regex};
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

use super::{ScoreCandidate, ScoreRequest};

static PEM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)-----BEGIN [A-Z0-9 ]+-----.*?(?:-----END [A-Z0-9 ]+-----|$)")
        .expect("valid PEM redaction regex")
});

static YAML_BLOCK_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?im)^(?:"#,
        r#"(?P<lineno>[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\t|→|:|-|[ \t]*\|))(?P<i_lineno>[ \t]*)(?P<list_lineno>-[ \t]+)?"#,
        r#"|(?P<diff_plus>\+)(?P<i_plus>[ \t]*)(?P<list_plus>-[ \t]+)?"#,
        r#"|(?P<diff_minus>-)(?:(?P<i_minus>[ \t]{2,})(?P<list_minus>-[ \t]+)?|(?P<list_minus2>-[ \t]+)?)"#,
        r#"|(?P<i_plain>[ \t]*)(?P<list_plain>-[ \t]+)?"#,
        r#")"#,
        r#"(?:\\?["'])?(?:[\w.-]*(?:key|token|secret|password|passwd|passphrase|pwd|credentials?)[\w.-]*|(?:[\w.-]*[_.-])?pass)(?:\\?["'])?"#,
        r#"[ \t]*:[ \t]*"#,
        r#"(?:(?:!!?[A-Za-z0-9_/-]+|&[A-Za-z0-9_-]+)[ \t]*)*"#,
        r#"(?P<block_ind>[|>](?:[+-][1-9]?|[1-9][+-]?)?)?[ \t]*(?:#[^\r\n]*)?\r?\n"#,
    ))
    .expect("valid YAML block scalar header regex")
});

static LINE_NUMBER_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\t|→|:|-|[ \t]*\|)")
        .expect("valid line-number prefix regex")
});

static ESCAPED_YAML_BLOCK_SCALAR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?i)((?:^|\\n|[ \t"'])"#,
        r#"(?:[+-]|[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\\t|\t|→|:|-|[ \t]*\|))?"#,
        r#"[ \t]*(?:-[ \t]+)?(?:\\?["'])?(?:[\w.-]*(?:key|token|secret|password|passwd|passphrase|pwd|credentials?)[\w.-]*|(?:[\w.-]*[_.-])?pass)(?:\\?["'])?"#,
        r#"[ \t]*:[ \t]*(?:(?:!!?[A-Za-z0-9_/-]+|&[A-Za-z0-9_-]+)[ \t]*)*(?:[|>](?:[+-][1-9]?|[1-9][+-]?)?)?[ \t]*(?:#(?:[^"\\\r\n]|\\[^"n\r\n])*)?\\n)"#,
        r#"((?:(?:[+-]|[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\\t|\t|→|:|-|[ \t]*\|))?[ \t]*\\n)*"#,
        r#"(?:[+-]|[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\\t|\t|→|:|-|[ \t]*\|))?(?:[ \t]+|-[ \t]+)(?:[^"\\\r\n]|\\[^"n\r\n])+"#,
        r#"(?:\\n(?:(?:[+-]|[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\\t|\t|→|:|-|[ \t]*\|))?[ \t]*\\n)*"#,
        r#"(?:[+-]|[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\\t|\t|→|:|-|[ \t]*\|))?(?:[ \t]+|-[ \t]+)(?:[^"\\\r\n]|\\[^"n\r\n])+)*)"#,
    ))
    .expect("valid escaped YAML block scalar regex")
});

static YAML_ENV_VAR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?im)"#,
        r#"((?:^(?:[+-]|[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\\t|\t|→|:|-|[ \t]*\|)[+-]?)?[ \t]*(?:-[ \t]+)?)?"#,
        r#"(?:\\?["'])?(?:name|key)(?:\\?["'])?[ \t]*:[ \t]*(?:\\?["'])?"#,
        r#"[\w.-]*(?:key|token|secret|password|passwd|pass|pwd|authorization|credentials?)[\w.-]*"#,
        r#"(?:\\?["'])?[ \t]*(?:\r?\n|\\n)"#,
        r#"(?:[+-]|[ \t]*(?:[A-Za-z0-9_./][A-Za-z0-9_./-]*[:\-])?\d+(?:\\t|\t|→|:|-|[ \t]*\|)[+-]?)?[ \t]*"#,
        r#"(?:\\?["'])?value(?:\\?["'])?[ \t]*:[ \t]*)"#,
        r#"(?:\\"(?:[^\\\r\n]|\\[^"\r\n])*(?:\\"|$)"#,
        r#"|"(?:\\"|[^"\r\n])*(?:"|$)"#,
        r#"|'(?:\\'|[^'\r\n])*(?:'|$)"#,
        r#"|(?:[^"\\\r\n]|\\[^"n\r\n])+)"#,
    ))
    .expect("valid YAML env var regex")
});

static JSON_ENV_VAR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?i)"#,
        r#"((?:\\?["'])(?:name|key)(?:\\?["'])[ \t]*:[ \t]*(?:\\?["'])"#,
        r#"[\w.-]*(?:key|token|secret|password|passwd|pass|pwd|authorization|credentials?)[\w.-]*"#,
        r#"(?:\\?["'])[ \t]*,[ \t]*(?:\\?["'])value(?:\\?["'])[ \t]*:[ \t]*)"#,
        r#"(?:\\"(?:[^\\\r\n]|\\[^"\r\n])*(?:\\"|$)"#,
        r#"|"(?:\\"|[^"\r\n])*(?:"|$)"#,
        r#"|'(?:\\'|[^'\r\n])*(?:'|$)"#,
        r#"|[^\r\n,}\]]+)"#,
    ))
    .expect("valid JSON env var regex")
});

static SETDEFAULT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?i)"#,
        r#"(\bsetdefault[ \t]*\([ \t]*(?:\\?["'])[\w.-]*(?:key|token|secret|password|passwd|pass|pwd|authorization|credentials?)[\w.-]*(?:\\?["'])[ \t]*,[ \t]*)"#,
        r#"(?:\\"(?:[^\\\r\n]|\\[^"\r\n])*(?:\\"|$)"#,
        r#"|"(?:\\"|[^"\r\n])*(?:"|$)"#,
        r#"|'(?:\\'|[^'\r\n])*(?:'|$)"#,
        r#"|[^)\r\n]+)"#,
    ))
    .expect("valid setdefault redaction regex")
});

static HIGH_ENTROPY_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?im)((?:^|\\n)\s*[\w.-]+:\s*)[A-Za-z0-9+/_=-]{41,}[ \t]*")
        .expect("valid high-entropy header regex")
});

static URL_USERPASS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(://[^/\s:@]*:)[^@\s]+@").expect("valid URL user:pass regex"));

static URL_USERONLY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/\s:@]+@").expect("valid URL token@host regex")
});

static AUTH_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?i)"#,
        r#"(?P<p1>(?:\\?["'])?Authorization(?:\\?["'])?\s*:\s*\\")(?:[^\\\r\n]|\\[^"\r\n])*"#,
        r#"|(?P<p2>(?:\\?["'])?Authorization(?:\\?["'])?\s*:\s*")(?:\\"|[^"\r\n])*"#,
        r#"|(?P<p3>(?:\\?["'])?Authorization(?:\\?["'])?\s*:\s*')(?:\\'|[^'\r\n])*"#,
        r#"|(?P<p4>\\"Authorization\s*:\s*)(?:[^\\\r\n]|\\[^"\r\n])*"#,
        r#"|(?P<p5>"Authorization\s*:\s*)(?:\\"|[^"\r\n])*"#,
        r#"|(?P<p6>'Authorization\s*:\s*)(?:\\'|[^'\r\n])*"#,
        r#"|(?P<p7>\bAuthorization\s*:\s*)[^\r\n]*"#,
    ))
    .expect("valid auth header regex")
});

static AWS_SIGV4_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(\b(?:X-Amz-)?Signature=)[0-9a-f]{16,}")
        .expect("valid AWS SigV4 signature regex")
});

static BEARER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+").expect("valid bearer token regex")
});

static COOKIE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"(?i)"#,
        r#"(?P<p1>(?:\\?["'])?(?:Set-)?Cookie(?:\\?["'])?\s*:\s*\\")(?:[^\\\r\n]|\\[^"\r\n])*"#,
        r#"|(?P<p2>(?:\\?["'])?(?:Set-)?Cookie(?:\\?["'])?\s*:\s*")(?:\\"|[^"\r\n])*"#,
        r#"|(?P<p3>(?:\\?["'])?(?:Set-)?Cookie(?:\\?["'])?\s*:\s*')(?:\\'|[^'\r\n])*"#,
        r#"|(?P<p4>\b(?:Set-)?Cookie\s*:\s*)[^\r\n]*"#,
    ))
    .expect("valid cookie header regex")
});

static CLI_PASSWORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?im)(--(?:(?:[a-z0-9_-]+[-_])?(?:password|passwd|pass|passphrase|token|api[-_]key|apikey|secret|auth[-_]token)|[a-z0-9_-]+[-_]key|auth)(?:=|\s+))(?:\\"(?:[^\\\r\n]|\\[^"\r\n])*(?:\\"|$)|"(?:\\"|[^"\r\n])*(?:"|$)|'(?:\\'|[^'\r\n])*(?:'|$)|\S+)"#,
    )
    .expect("valid CLI secret flag regex")
});

static DB_CLI_PASS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(\b(?:mysql|mysqldump|psql)\b[^\n|;&]*?\s-p)\S+")
        .expect("valid db CLI -p regex")
});

static CURL_USER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(\bcurl\b[^\n]*?\s(?:-u\s*|--user[= ]))\S+").expect("valid curl user regex")
});

static PROVIDER_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    // Matches well-known API token prefixes including cfat_ and aisg_ tokens.
    Regex::new(
        r"(^|[^A-Za-z0-9_]|\\[ntr])(?:(?:sk_live_|sk_test_|rk_|xox[a-zA-Z]-|glpat-|npm_|hf_|cfat_|aisg_)[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{30,})",
    )
    .expect("valid provider prefix regex")
});

static GENERIC_ASSIGN_RE: LazyLock<Regex> = LazyLock::new(|| {
    // Closed list of known type names for typed variable declarations (prevents ordinary words
    // like `final password: XSEC host=db1` from matching `XSEC host` as a type span).
    const KNOWN_DECL_TYPE: &str = concat!(
        r#"(?:"#,
        r#"string\??"#,
        r#"|(?:&[ \t]*(?:'[a-z_]+[ \t]+)?(?:mut[ \t]+)?)?(?:str|\[u8\])"#,
        r#"|bytes?"#,
        r#"|\[\]byte"#,
        r#"|vec<u8>"#,
        r#"|option<(?:string|&[ \t]*(?:'[a-z_]+[ \t]+)?str)>"#,
        r#"|(?:const[ \t]+)?char[ \t]*\*"#,
        r#"|any"#,
        r#"|unknown"#,
        r#"|secret(?:string)?"#,
        r#")"#,
    );
    let pattern = concat!(
        r#"(?im)"#,
        // Colon-annotated typed declarations gated on an explicit declaration keyword and a
        // closed list of known type names (prevents `final password: XSEC host=db1` from
        // treating `XSEC host` as a type span). Unquoted values redact through EOL.
        r#"(?P<p0>\b(?:const|let|var|static|final|val)[ \t]+(?:mut[ \t]+)?[A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|AUTHORIZATION|CREDENTIALS?)[A-Z0-9_.-]*[ \t]*:[ \t]*{TY}[ \t]*=[ \t]*)"#,
        r#"(?:\\"(?:[^\\\r\n]|\\[^"\r\n])*(?:\\"|$)"#,
        r#"|"(?:\\"|[^"\r\n])*(?:"|$)"#,
        r#"|'(?:\\'|[^'\r\n])*(?:'|$)"#,
        r#"|[^\r\n]+)"#,
        // No-colon typed declarations (e.g. Go `var password MyType = ...`,
        // `var tokens map[string]string = ...`): never retain type text in the prefix;
        // replace everything after the identifier through EOL with ` = [REDACTED]`.
        r#"|(?P<p0_nocolon>\b(?:const|let|var|static|final|val)[ \t]+(?:mut[ \t]+)?[A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|AUTHORIZATION|CREDENTIALS?)[A-Z0-9_.-]*)[ \t]+[^=\r\n:]+=[ \t]*[^\r\n]+"#,
        // Assignment and equality operators (:=, =>, ===, ==, =): no untagged type-annotation span.
        r#"|(?P<p1>\b[A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|AUTHORIZATION|CREDENTIALS?)[A-Z0-9_.-]*(?:\\?["'])?(?:[ \t]*\])?[ \t]*(?::=|=>|===|==|=)[ \t]*)"#,
        r#"(?:(?:(?:Bearer|Basic|Digest|Token|ApiKey|OAuth)[ \t]+)?\[REDACTED(?: JWT| PEM)?\]\S*"#,
        r#"|[\[{][^\r\n]*"#,
        r#"|\\"(?:[^\\\r\n]|\\[^"\r\n])*(?:\\"|$)"#,
        r#"|"(?:\\"|[^"\r\n])*(?:"|$)"#,
        r#"|'(?:\\'|[^'\r\n])*(?:'|$)"#,
        r#"|(?:(?:Bearer|Basic|Digest|Token|ApiKey|OAuth)[ \t]+)?\S+)"#,
        // Quoted key + colon ("key": ..., 'key': ..., \"key\": ...): JSON/dict delimiter stops.
        r#"|(?P<p2>(?:\\"[A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|CREDENTIALS?)[A-Z0-9_.-]*\\"|"[A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|CREDENTIALS?)[A-Z0-9_.-]*"|'[A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|CREDENTIALS?)[A-Z0-9_.-]*')[ \t]*:[ \t]*)"#,
        r#"(?:\\"(?:[^\\\r\n]|\\[^"\r\n])*(?:\\"|$)"#,
        r#"|"(?:\\"|[^"\r\n])*(?:"|$)"#,
        r#"|'(?:\\'|[^'\r\n])*(?:'|$)"#,
        r#"|(?:(?:Bearer|Basic|Digest|Token|ApiKey|OAuth)[ \t]+)?\[REDACTED(?: JWT| PEM)?\](?:[^\r\n"',}\];|&\\]|\\[^"n\r\n])*"#,
        r#"|[\[{][^\r\n]*"#,
        r#"|(?:[^\r\n"',}\];|&\\]|\\[^"n\r\n])+)"#,
        // Unquoted key + colon (plain text / YAML / logs): redact unquoted values through EOL.
        r#"|(?P<p3>\b[A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|CREDENTIALS?)[A-Z0-9_.-]*[ \t]*:[ \t]*)"#,
        r#"(?:\\"(?:[^\\\r\n]|\\[^"\r\n])*(?:\\"|$)"#,
        r#"|"(?:\\"|[^"\r\n])*(?:"|$)"#,
        r#"|'(?:\\'|[^'\r\n])*(?:'|$)"#,
        r#"|[^\r\n]+)"#,
    )
    .replace("{TY}", KNOWN_DECL_TYPE);
    Regex::new(&pattern).expect("valid generic secret assignment regex")
});

static JWT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(^|[^A-Za-z0-9_]|\\[ntr])eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*")
        .expect("valid JWT regex")
});

static SK_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(^|[^A-Za-z0-9_]|\\[ntr])sk-[A-Za-z0-9_-]{16,}").expect("valid sk- key regex")
});

static GITHUB_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(^|[^A-Za-z0-9_]|\\[ntr])(?:(?:ghp_|gho_|ghs_|ghu_|ghr_)[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})",
    )
    .expect("valid GitHub token regex")
});

static AWS_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(^|[^A-Za-z0-9_]|\\[ntr])(?:AKIA|ASIA)[A-Z0-9]{16}\b")
        .expect("valid AWS key regex")
});

fn replace_named_prefix(caps: &Captures<'_>) -> String {
    if let Some(m) = caps.name("p0_nocolon") {
        return format!("{} = [REDACTED]", m.as_str());
    }
    let prefix = ["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"]
        .into_iter()
        .find_map(|name| caps.name(name))
        .map(|m| m.as_str())
        .unwrap_or("");
    format!("{prefix}[REDACTED]")
}

fn compact_json_key(key: &str) -> String {
    key.chars()
        .filter(|c| !matches!(c, '_' | '-' | '.'))
        .flat_map(char::to_lowercase)
        .collect()
}

fn json_key_segments(key: &str) -> Vec<String> {
    let chars: Vec<char> = key.chars().collect();
    let mut segments = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_ascii_alphanumeric() {
            if !cur.is_empty() {
                segments.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if !cur.is_empty() {
            let prev = chars[i - 1];
            let next = chars.get(i + 1).copied();
            let boundary = (prev.is_ascii_lowercase() && c.is_ascii_uppercase())
                || (prev.is_ascii_alphabetic() && c.is_ascii_digit())
                || (prev.is_ascii_digit() && c.is_ascii_alphabetic())
                || (prev.is_ascii_uppercase()
                    && c.is_ascii_uppercase()
                    && next.is_some_and(|n| n.is_ascii_lowercase()));
            if boundary {
                segments.push(std::mem::take(&mut cur));
            }
        }
        cur.push(c.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        segments.push(cur);
    }
    segments
}

fn is_excluded_compact_json_key(compact: &str) -> bool {
    matches!(
        compact,
        "maxtokens"
            | "totaltokens"
            | "prompttokens"
            | "completiontokens"
            | "inputtokens"
            | "outputtokens"
            | "cachedtokens"
            | "reasoningtokens"
            | "thresholdtokens"
            | "targettokens"
            | "sessionid"
            | "threadid"
            | "conversationid"
            | "userid"
            | "keyid"
            | "publickey"
            | "publickeyid"
            | "tokenlimit"
            | "tokencount"
            | "tokentype"
            | "passrate"
            | "passed"
            | "passport"
            | "bypass"
            | "compass"
            | "overpass"
            | "underpass"
            | "surpass"
            | "encompass"
            | "trespass"
    )
}

fn is_always_sensitive_compact_json_key(compact: &str, raw_key: &str) -> bool {
    if matches!(compact, "key" | "keys" | "pass" | "token" | "auth") {
        return true;
    }
    const SENSITIVE_SUBSTRINGS: &[&str] = &[
        "password",
        "passwd",
        "passphrase",
        "pwd",
        "secret",
        "apikey",
        "accesskey",
        "privatekey",
        "signingkey",
        "encryptionkey",
        "masterkey",
        "sessionkey",
        "secretkey",
        "authkey",
        "clientkey",
        "bearer",
        "authorization",
        "cookie",
        "setcookie",
        "credential",
        "jwt",
        "accesstoken",
        "refreshtoken",
        "authtoken",
        "sessiontoken",
        "apitoken",
        "idtoken",
        "bearertoken",
        "csrf",
        "xsrf",
        "oauth",
    ];
    if SENSITIVE_SUBSTRINGS
        .iter()
        .any(|needle| compact.contains(needle))
    {
        return true;
    }
    if compact.ends_with("token")
        || compact.ends_with("secret")
        || compact.ends_with("secrets")
        || compact.ends_with("password")
        || compact.ends_with("passwords")
        || compact.ends_with("passwd")
        || compact.ends_with("pwd")
        || compact.ends_with("pass")
        || compact.ends_with("apikey")
        || compact.ends_with("apikeys")
        || compact.ends_with("privatekey")
        || compact.ends_with("credential")
        || compact.ends_with("credentials")
        || compact.ends_with("authkey")
        || compact.ends_with("accesskey")
    {
        return true;
    }
    let segments = json_key_segments(raw_key);
    if segments
        .iter()
        .any(|s| matches!(s.as_str(), "token" | "pass" | "passphrase"))
    {
        return true;
    }
    if segments
        .iter()
        .rev()
        .find(|s| !s.bytes().all(|b| b.is_ascii_digit()))
        .is_some_and(|s| matches!(s.as_str(), "key" | "keys"))
    {
        return true;
    }
    let lower = raw_key.to_ascii_lowercase();
    lower.ends_with("_key")
        || lower.ends_with("-key")
        || lower.ends_with("_keys")
        || lower.ends_with("-keys")
}

fn is_sensitive_json_key(key: &str) -> bool {
    let compact = compact_json_key(key);
    if is_excluded_compact_json_key(&compact) {
        return false;
    }
    is_always_sensitive_compact_json_key(&compact, key) || compact.ends_with("tokens")
}

fn is_sensitive_json_key_for_value(key: &str, val: &Value) -> bool {
    let compact = compact_json_key(key);
    if is_excluded_compact_json_key(&compact) {
        return false;
    }
    if is_always_sensitive_compact_json_key(&compact, key) {
        return true;
    }
    compact.ends_with("tokens") && !val.is_number()
}

fn is_secret_cli_flag(arg: &str) -> bool {
    let trimmed = arg.trim();
    if matches!(trimmed, "-p" | "-u") {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "--password"
            | "--passwd"
            | "--pass"
            | "--passphrase"
            | "--token"
            | "--api-key"
            | "--api_key"
            | "--apikey"
            | "--secret"
            | "--secret-key"
            | "--secret_key"
            | "--private-key"
            | "--private_key"
            | "--auth-token"
            | "--auth_token"
            | "--auth"
            | "--user"
    ) {
        return true;
    }
    let Some(rest) = lower.strip_prefix("--") else {
        return false;
    };
    const COMPOUND_SUFFIXES: &[&str] = &[
        "-password",
        "_password",
        "-passwd",
        "_passwd",
        "-pass",
        "_pass",
        "-passphrase",
        "_passphrase",
        "-token",
        "_token",
        "-api-key",
        "_api_key",
        "-api_key",
        "_api-key",
        "-apikey",
        "_apikey",
        "-secret",
        "_secret",
        "-auth-token",
        "_auth_token",
        "-key",
        "_key",
    ];
    COMPOUND_SUFFIXES.iter().any(|suffix| {
        rest.strip_suffix(suffix).is_some_and(|prefix| {
            !prefix.is_empty()
                && prefix
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        })
    })
}

const MAX_JSON_REDACT_DEPTH: usize = 4;
const MAX_FAILED_JSON_ATTEMPTS: usize = 256;
const MAX_FAILED_JSON_PARSE_BYTES: usize = 128 * 1024;
/// Maximum serialized output bytes produced by streaming JSON redaction before failing closed.
const MAX_REDACT_JSON_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum number of JSON containers (objects + arrays) visited during streaming JSON redaction.
/// Streaming writes redacted JSON directly without building a `serde_json::Value` AST, so normal
/// ~150 KiB tool results with thousands of rows use O(output) heap (~150 KiB) while huge dense
/// adversarial payloads (`{"a":[{"":0},...]}`) still abort promptly and fail closed.
const MAX_REDACT_JSON_CONTAINERS: usize = 32_768;
const REDACT_BUDGET_EXCEEDED_ERR: &str = "redact json stream budget exceeded";

struct StreamingRedactState {
    out: String,
    depth: usize,
    containers: usize,
    max_containers: usize,
    max_output_bytes: usize,
}

impl StreamingRedactState {
    fn new(depth: usize, initial_cap: usize) -> Self {
        Self {
            out: String::with_capacity(initial_cap.min(MAX_REDACT_JSON_OUTPUT_BYTES)),
            depth,
            containers: 0,
            max_containers: MAX_REDACT_JSON_CONTAINERS,
            max_output_bytes: MAX_REDACT_JSON_OUTPUT_BYTES,
        }
    }

    #[inline]
    fn charge_container(&mut self) -> Result<(), &'static str> {
        self.containers = self.containers.saturating_add(1);
        if self.containers > self.max_containers {
            return Err(REDACT_BUDGET_EXCEEDED_ERR);
        }
        Ok(())
    }

    #[inline]
    fn ensure_additional(&self, extra: usize) -> Result<(), &'static str> {
        if self.out.len().saturating_add(extra) > self.max_output_bytes {
            return Err(REDACT_BUDGET_EXCEEDED_ERR);
        }
        Ok(())
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> Result<(), &'static str> {
        self.ensure_additional(s.len())?;
        self.out.push_str(s);
        Ok(())
    }

    #[inline]
    fn push_char(&mut self, c: char) -> Result<(), &'static str> {
        self.ensure_additional(c.len_utf8())?;
        self.out.push(c);
        Ok(())
    }

    fn push_json_string(&mut self, s: &str) -> Result<(), &'static str> {
        struct BoundedWriter<'a> {
            state: &'a mut StreamingRedactState,
        }

        impl io::Write for BoundedWriter<'_> {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.state.out.len().saturating_add(buf.len()) > self.state.max_output_bytes {
                    return Err(io::Error::other(REDACT_BUDGET_EXCEEDED_ERR));
                }
                // `serde_json::to_writer` always emits valid UTF-8 for `&str`.
                let chunk = std::str::from_utf8(buf)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                self.state.out.push_str(chunk);
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        serde_json::to_writer(BoundedWriter { state: self }, s)
            .map_err(|_| REDACT_BUDGET_EXCEEDED_ERR)
    }

    fn push_f64(&mut self, v: f64) -> Result<(), &'static str> {
        match Number::from_f64(v) {
            Some(num) => self.push_str(&num.to_string()),
            None => self.push_str("null"),
        }
    }
}

/// Skips any JSON value while still counting containers against `StreamingRedactState`,
/// returning `true` if the value was JSON `null` and `false` otherwise.
struct BudgetedSkipValueSeed<'a> {
    state: &'a mut StreamingRedactState,
}

impl<'de> DeserializeSeed<'de> for BudgetedSkipValueSeed<'_> {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for BudgetedSkipValueSeed<'_> {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value to skip within container budget")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_string<E>(self, _: String) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(true)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(true)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        self.deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.state.charge_container().map_err(de::Error::custom)?;
        while seq
            .next_element_seed(BudgetedSkipValueSeed { state: self.state })?
            .is_some()
        {}
        Ok(false)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.state.charge_container().map_err(de::Error::custom)?;
        while map.next_key::<de::IgnoredAny>()?.is_some() {
            map.next_value_seed(BudgetedSkipValueSeed { state: self.state })?;
        }
        Ok(false)
    }
}

/// Validates a top-level JSON value within container budget without writing output, returning
/// `true` if the root value is an object or array.
struct BudgetedValidateContainerSeed<'a> {
    state: &'a mut StreamingRedactState,
}

impl<'de> DeserializeSeed<'de> for BudgetedValidateContainerSeed<'_> {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for BudgetedValidateContainerSeed<'_> {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON container within budget")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_string<E>(self, _: String) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(false)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        self.deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.state.charge_container().map_err(de::Error::custom)?;
        while seq
            .next_element_seed(BudgetedSkipValueSeed { state: self.state })?
            .is_some()
        {}
        Ok(true)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.state.charge_container().map_err(de::Error::custom)?;
        while map.next_key::<de::IgnoredAny>()?.is_some() {
            map.next_value_seed(BudgetedSkipValueSeed { state: self.state })?;
        }
        Ok(true)
    }
}

/// Skips any JSON value while counting containers against `StreamingRedactState`, returning
/// `(is_null, is_sensitive_env_name)` where `is_sensitive_env_name` is true only when
/// `inspect_env_name` is enabled and the top-level value is a JSON string matching
/// [`is_sensitive_json_key`].
struct InspectOrSkipValueSeed<'a> {
    state: &'a mut StreamingRedactState,
    inspect_env_name: bool,
}

impl<'de> DeserializeSeed<'de> for InspectOrSkipValueSeed<'_> {
    type Value = (bool, bool);

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for InspectOrSkipValueSeed<'_> {
    type Value = (bool, bool);

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value to redact within container budget")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok((false, false))
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok((false, false))
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok((false, false))
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok((false, false))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok((false, self.inspect_env_name && is_sensitive_json_key(v)))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok((false, self.inspect_env_name && is_sensitive_json_key(&v)))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok((true, false))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok((true, false))
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        self.deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.state.charge_container().map_err(de::Error::custom)?;
        while seq
            .next_element_seed(BudgetedSkipValueSeed { state: self.state })?
            .is_some()
        {}
        Ok((false, false))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.state.charge_container().map_err(de::Error::custom)?;
        while map.next_key::<de::IgnoredAny>()?.is_some() {
            map.next_value_seed(BudgetedSkipValueSeed { state: self.state })?;
        }
        Ok((false, false))
    }
}

/// Redacts a JSON value whose key is known to be sensitive: preserves `null` and replaces any
/// non-null value with `"[REDACTED]"` without allocating an AST. When `inspect_env_name` is
/// `true` (e.g. for `"key"` in `{"key": "DB_PASSWORD", "value": "..."}`), returns whether the
/// original string value matched [`is_sensitive_json_key`] so sibling `"value"` fields are
/// redacted too.
struct RedactNonNullSeed<'a> {
    state: &'a mut StreamingRedactState,
    inspect_env_name: bool,
}

impl<'de> DeserializeSeed<'de> for RedactNonNullSeed<'_> {
    type Value = bool;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        let (is_null, is_sensitive_env_name) = (InspectOrSkipValueSeed {
            state: self.state,
            inspect_env_name: self.inspect_env_name,
        })
        .deserialize(deserializer)?;
        if is_null {
            self.state.push_str("null").map_err(de::Error::custom)?;
        } else {
            self.state
                .push_str("\"[REDACTED]\"")
                .map_err(de::Error::custom)?;
        }
        Ok(is_sensitive_env_name)
    }
}

/// Redacts a JSON value under a `*tokens` key: preserves `null` and numeric counts, and replaces
/// strings/booleans/arrays/objects with `"[REDACTED]"`.
struct RedactTokensKeySeed<'a> {
    state: &'a mut StreamingRedactState,
}

impl<'de> DeserializeSeed<'de> for RedactTokensKeySeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for RedactTokensKeySeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value for a tokens-suffixed key")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.push_str("\"[REDACTED]\"").map_err(E::custom)
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.push_str(&v.to_string()).map_err(E::custom)
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.push_str(&v.to_string()).map_err(E::custom)
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.push_f64(v).map_err(E::custom)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.push_str("\"[REDACTED]\"").map_err(E::custom)
    }

    fn visit_string<E>(self, _: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.push_str("\"[REDACTED]\"").map_err(E::custom)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.push_str("null").map_err(E::custom)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.push_str("null").map_err(E::custom)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        self.deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.state.charge_container().map_err(de::Error::custom)?;
        while seq
            .next_element_seed(BudgetedSkipValueSeed { state: self.state })?
            .is_some()
        {}
        self.state
            .push_str("\"[REDACTED]\"")
            .map_err(de::Error::custom)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.state.charge_container().map_err(de::Error::custom)?;
        while map.next_key::<de::IgnoredAny>()?.is_some() {
            map.next_value_seed(BudgetedSkipValueSeed { state: self.state })?;
        }
        self.state
            .push_str("\"[REDACTED]\"")
            .map_err(de::Error::custom)
    }
}

#[derive(Clone, Copy)]
struct StreamedValueMeta {
    is_container: bool,
    is_null: bool,
    is_sensitive_env_name: bool,
    is_secret_flag_arg: bool,
}

/// Streams a JSON value directly into `state.out` with full key, env-var, CLI-argv, and nested
/// string redaction in O(output + nesting_depth) memory.
struct StreamingJsonValueSeed<'a> {
    state: &'a mut StreamingRedactState,
    need_leading_comma: bool,
    redact_if_string: bool,
}

impl<'a> StreamingJsonValueSeed<'a> {
    fn normal(state: &'a mut StreamingRedactState) -> Self {
        Self {
            state,
            need_leading_comma: false,
            redact_if_string: false,
        }
    }

    #[inline]
    fn write_comma_if_needed<E: de::Error>(&mut self) -> Result<(), E> {
        if self.need_leading_comma {
            self.state.push_char(',').map_err(E::custom)?;
            self.need_leading_comma = false;
        }
        Ok(())
    }
}

impl<'de> DeserializeSeed<'de> for StreamingJsonValueSeed<'_> {
    type Value = StreamedValueMeta;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StreamingJsonValueSeed<'_> {
    type Value = StreamedValueMeta;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value for streaming redaction")
    }

    fn visit_bool<E>(mut self, v: bool) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.write_comma_if_needed()?;
        self.state
            .push_str(if v { "true" } else { "false" })
            .map_err(E::custom)?;
        Ok(StreamedValueMeta {
            is_container: false,
            is_null: false,
            is_sensitive_env_name: false,
            is_secret_flag_arg: false,
        })
    }

    fn visit_i64<E>(mut self, v: i64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.write_comma_if_needed()?;
        self.state.push_str(&v.to_string()).map_err(E::custom)?;
        Ok(StreamedValueMeta {
            is_container: false,
            is_null: false,
            is_sensitive_env_name: false,
            is_secret_flag_arg: false,
        })
    }

    fn visit_u64<E>(mut self, v: u64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.write_comma_if_needed()?;
        self.state.push_str(&v.to_string()).map_err(E::custom)?;
        Ok(StreamedValueMeta {
            is_container: false,
            is_null: false,
            is_sensitive_env_name: false,
            is_secret_flag_arg: false,
        })
    }

    fn visit_f64<E>(mut self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.write_comma_if_needed()?;
        self.state.push_f64(v).map_err(E::custom)?;
        Ok(StreamedValueMeta {
            is_container: false,
            is_null: false,
            is_sensitive_env_name: false,
            is_secret_flag_arg: false,
        })
    }

    fn visit_str<E>(mut self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.write_comma_if_needed()?;
        if self.redact_if_string {
            self.state.push_str("\"[REDACTED]\"").map_err(E::custom)?;
            return Ok(StreamedValueMeta {
                is_container: false,
                is_null: false,
                is_sensitive_env_name: false,
                is_secret_flag_arg: false,
            });
        }
        let is_sensitive_env_name = is_sensitive_json_key(v);
        let is_secret_flag_arg = is_secret_cli_flag(v);
        let redacted = redact_secrets_with_depth(v, self.state.depth);
        self.state.push_json_string(&redacted).map_err(E::custom)?;
        Ok(StreamedValueMeta {
            is_container: false,
            is_null: false,
            is_sensitive_env_name,
            is_secret_flag_arg,
        })
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.visit_str(&v)
    }

    fn visit_none<E>(mut self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.write_comma_if_needed()?;
        self.state.push_str("null").map_err(E::custom)?;
        Ok(StreamedValueMeta {
            is_container: false,
            is_null: true,
            is_sensitive_env_name: false,
            is_secret_flag_arg: false,
        })
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.visit_none()
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: de::Deserializer<'de>,
    {
        self.deserialize(deserializer)
    }

    fn visit_seq<A>(mut self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.write_comma_if_needed()?;
        self.state.charge_container().map_err(de::Error::custom)?;
        self.state.push_char('[').map_err(de::Error::custom)?;
        let mut first = true;
        let mut redact_next_string = false;
        while let Some(meta) = seq.next_element_seed(StreamingJsonValueSeed {
            state: self.state,
            need_leading_comma: !first,
            redact_if_string: redact_next_string,
        })? {
            first = false;
            redact_next_string = meta.is_secret_flag_arg;
        }
        self.state.push_char(']').map_err(de::Error::custom)?;
        Ok(StreamedValueMeta {
            is_container: true,
            is_null: false,
            is_sensitive_env_name: false,
            is_secret_flag_arg: false,
        })
    }

    fn visit_map<A>(mut self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.write_comma_if_needed()?;
        self.state.charge_container().map_err(de::Error::custom)?;
        self.state.push_char('{').map_err(de::Error::custom)?;

        let mut first = true;
        let mut sensitive_env_entry = false;
        let mut deferred_value_spans: Vec<(usize, usize)> = Vec::new();

        while let Some(key) = map.next_key::<String>()? {
            if !first {
                self.state.push_char(',').map_err(de::Error::custom)?;
            }
            first = false;

            self.state
                .push_json_string(&key)
                .map_err(de::Error::custom)?;
            self.state.push_char(':').map_err(de::Error::custom)?;

            let compact = compact_json_key(&key);
            let is_excluded = is_excluded_compact_json_key(&compact);
            let always_sensitive =
                !is_excluded && is_always_sensitive_compact_json_key(&compact, &key);
            let tokens_key = !is_excluded && !always_sensitive && compact.ends_with("tokens");
            let is_name_or_key =
                key.eq_ignore_ascii_case("name") || key.eq_ignore_ascii_case("key");
            let is_value_key = key.eq_ignore_ascii_case("value");

            let triggered_sensitive_env_name = if always_sensitive {
                map.next_value_seed(RedactNonNullSeed {
                    state: self.state,
                    inspect_env_name: is_name_or_key,
                })?
            } else if sensitive_env_entry && is_value_key {
                map.next_value_seed(RedactNonNullSeed {
                    state: self.state,
                    inspect_env_name: false,
                })?;
                false
            } else if tokens_key {
                map.next_value_seed(RedactTokensKeySeed { state: self.state })?;
                false
            } else if is_name_or_key {
                let meta = map.next_value_seed(StreamingJsonValueSeed::normal(self.state))?;
                meta.is_sensitive_env_name
            } else if is_value_key {
                let val_start = self.state.out.len();
                let meta = map.next_value_seed(StreamingJsonValueSeed::normal(self.state))?;
                let val_end = self.state.out.len();
                if !meta.is_null {
                    deferred_value_spans.push((val_start, val_end));
                }
                false
            } else {
                map.next_value_seed(StreamingJsonValueSeed::normal(self.state))?;
                false
            };

            if triggered_sensitive_env_name && !sensitive_env_entry {
                sensitive_env_entry = true;
                if !deferred_value_spans.is_empty() {
                    const REDACTED_JSON_STR: &str = "\"[REDACTED]\"";
                    let first_start = deferred_value_spans[0].0;
                    let mut removed = 0usize;
                    let mut added = 0usize;
                    for &(start, end) in &deferred_value_spans {
                        removed = removed.saturating_add(end - start);
                        added = added.saturating_add(REDACTED_JSON_STR.len());
                    }
                    let new_total_len = self
                        .state
                        .out
                        .len()
                        .saturating_sub(removed)
                        .saturating_add(added);
                    if new_total_len > self.state.max_output_bytes {
                        return Err(de::Error::custom(REDACT_BUDGET_EXCEEDED_ERR));
                    }
                    let mut rebuilt =
                        String::with_capacity(new_total_len.saturating_sub(first_start));
                    let mut cursor = first_start;
                    for (start, end) in deferred_value_spans.drain(..) {
                        rebuilt.push_str(&self.state.out[cursor..start]);
                        rebuilt.push_str(REDACTED_JSON_STR);
                        cursor = end;
                    }
                    rebuilt.push_str(&self.state.out[cursor..]);
                    self.state.out.truncate(first_start);
                    self.state.out.push_str(&rebuilt);
                }
            }
        }

        self.state.push_char('}').map_err(de::Error::custom)?;
        Ok(StreamedValueMeta {
            is_container: true,
            is_null: false,
            is_sensitive_env_name: false,
            is_secret_flag_arg: false,
        })
    }
}

enum StreamedJsonRedact {
    Redacted(String, usize),
    NotContainer(usize),
    OverBudget,
    SyntaxError(serde_json::Error),
}

fn stream_redact_json_exact(
    input: &str,
    depth: usize,
    fail_redact_only: bool,
) -> StreamedJsonRedact {
    // Phase 1: fast syntax-and-budget-only validation pass without allocating output or
    // recursively redacting nested strings. Malformed candidates fail immediately in O(n).
    let mut check_state = StreamingRedactState::new(depth, 0);
    let mut check_de = serde_json::Deserializer::from_str(input);
    match (BudgetedValidateContainerSeed {
        state: &mut check_state,
    })
    .deserialize(&mut check_de)
    {
        Ok(true) => {
            if let Err(err) = check_de.end() {
                return StreamedJsonRedact::SyntaxError(err);
            }
            if fail_redact_only {
                return StreamedJsonRedact::Redacted("[REDACTED]".to_owned(), input.len());
            }
        }
        Ok(false) => {
            return match check_de.end() {
                Ok(()) => StreamedJsonRedact::NotContainer(input.len()),
                Err(err) => StreamedJsonRedact::SyntaxError(err),
            };
        }
        Err(err) => {
            return if err.to_string().contains(REDACT_BUDGET_EXCEEDED_ERR) {
                StreamedJsonRedact::OverBudget
            } else {
                StreamedJsonRedact::SyntaxError(err)
            };
        }
    }

    // Phase 2: syntax and container budget validated; stream-redact the verified JSON container.
    let mut state = StreamingRedactState::new(depth, input.len());
    let mut de = serde_json::Deserializer::from_str(input);
    match StreamingJsonValueSeed::normal(&mut state).deserialize(&mut de) {
        Ok(meta) => match de.end() {
            Ok(()) if meta.is_container => StreamedJsonRedact::Redacted(state.out, input.len()),
            Ok(()) => StreamedJsonRedact::NotContainer(input.len()),
            Err(err) => StreamedJsonRedact::SyntaxError(err),
        },
        Err(err) => {
            if err.to_string().contains(REDACT_BUDGET_EXCEEDED_ERR) {
                StreamedJsonRedact::OverBudget
            } else {
                StreamedJsonRedact::SyntaxError(err)
            }
        }
    }
}

fn stream_redact_json_prefix(
    slice: &str,
    depth: usize,
    fail_redact_only: bool,
) -> StreamedJsonRedact {
    // Phase 1: fast syntax-and-budget-only validation pass without allocating output or
    // recursively redacting nested strings. Malformed candidates fail immediately in O(n).
    let mut check_state = StreamingRedactState::new(depth, 0);
    let mut check_cursor = Cursor::new(slice.as_bytes());
    let mut check_de = serde_json::Deserializer::from_reader(&mut check_cursor);
    let consumed = match (BudgetedValidateContainerSeed {
        state: &mut check_state,
    })
    .deserialize(&mut check_de)
    {
        Ok(true) => {
            let consumed = check_cursor.position() as usize;
            if fail_redact_only {
                return StreamedJsonRedact::Redacted("\"[REDACTED]\"".to_owned(), consumed);
            }
            consumed
        }
        Ok(false) => {
            return StreamedJsonRedact::NotContainer(check_cursor.position() as usize);
        }
        Err(err) => {
            return if err.to_string().contains(REDACT_BUDGET_EXCEEDED_ERR) {
                StreamedJsonRedact::OverBudget
            } else {
                StreamedJsonRedact::SyntaxError(err)
            };
        }
    };

    // Phase 2: syntax and container budget validated; stream-redact the verified JSON prefix.
    let mut state = StreamingRedactState::new(depth, consumed);
    let mut cursor = Cursor::new(slice.as_bytes());
    let mut de = serde_json::Deserializer::from_reader(&mut cursor);
    match StreamingJsonValueSeed::normal(&mut state).deserialize(&mut de) {
        Ok(meta) if meta.is_container => {
            StreamedJsonRedact::Redacted(state.out, cursor.position() as usize)
        }
        Ok(_) => StreamedJsonRedact::NotContainer(cursor.position() as usize),
        Err(err) => {
            if err.to_string().contains(REDACT_BUDGET_EXCEEDED_ERR) {
                StreamedJsonRedact::OverBudget
            } else {
                StreamedJsonRedact::SyntaxError(err)
            }
        }
    }
}

fn preceded_by_sensitive_label(prefix: &str) -> bool {
    let s = prefix.trim_end();
    let s = if let Some(rest) = s.strip_suffix(":=") {
        rest
    } else if let Some(rest) = s.strip_suffix("=>") {
        rest
    } else if let Some(rest) = s.strip_suffix("===") {
        rest
    } else if let Some(rest) = s.strip_suffix("==") {
        rest
    } else if let Some(rest) = s.strip_suffix(':') {
        rest
    } else if let Some(rest) = s.strip_suffix('=') {
        rest
    } else {
        return false;
    };
    let mut s = s.trim_end_matches([' ', '\t']);
    if let Some(rest) = s.strip_suffix(']') {
        s = rest.trim_end_matches([' ', '\t']);
    }
    if let Some(rest) = s.strip_suffix("\\\"") {
        s = rest;
    } else if let Some(rest) = s.strip_suffix('"') {
        s = rest;
    } else if let Some(rest) = s.strip_suffix('\'') {
        s = rest;
    }
    let bytes = s.as_bytes();
    let mut start = bytes.len();
    while start > 0 {
        let b = bytes[start - 1];
        if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-') {
            start -= 1;
        } else {
            break;
        }
    }
    if start == bytes.len() {
        return false;
    }
    is_sensitive_json_key(&s[start..])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbeddedJsonCandidate {
    None,
    Plain,
    Escaped,
}

fn next_non_ws_index(bytes: &[u8], start: usize) -> Option<usize> {
    bytes[start..]
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map(|rel| start + rel)
}

fn classify_embedded_json_candidate(
    input: &str,
    scan: usize,
    last_close_brace: Option<usize>,
    last_close_bracket: Option<usize>,
) -> EmbeddedJsonCandidate {
    let bytes = input.as_bytes();
    match bytes[scan] {
        b'{' => {
            if last_close_brace.is_none_or(|last| last <= scan) {
                return EmbeddedJsonCandidate::None;
            }
            let Some(idx) = next_non_ws_index(bytes, scan + 1) else {
                return EmbeddedJsonCandidate::None;
            };
            if bytes[idx] == b'"' {
                EmbeddedJsonCandidate::Plain
            } else if bytes[idx] == b'\\' && idx + 1 < bytes.len() && bytes[idx + 1] == b'"' {
                EmbeddedJsonCandidate::Escaped
            } else {
                EmbeddedJsonCandidate::None
            }
        }
        b'[' => {
            if last_close_bracket.is_none_or(|last| last <= scan) {
                return EmbeddedJsonCandidate::None;
            }
            let Some(idx) = next_non_ws_index(bytes, scan + 1) else {
                return EmbeddedJsonCandidate::None;
            };
            if bytes[idx] == b'\\' && idx + 1 < bytes.len() && bytes[idx + 1] == b'"' {
                EmbeddedJsonCandidate::Escaped
            } else if bytes[idx] == b'{' {
                if let Some(inner_idx) = next_non_ws_index(bytes, idx + 1)
                    && bytes[inner_idx] == b'\\'
                    && inner_idx + 1 < bytes.len()
                    && bytes[inner_idx + 1] == b'"'
                {
                    EmbeddedJsonCandidate::Escaped
                } else {
                    EmbeddedJsonCandidate::Plain
                }
            } else if matches!(bytes[idx], b'[' | b'"')
                || (preceded_by_sensitive_label(&input[..scan])
                    && matches!(bytes[idx], b']' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'))
            {
                EmbeddedJsonCandidate::Plain
            } else {
                EmbeddedJsonCandidate::None
            }
        }
        _ => EmbeddedJsonCandidate::None,
    }
}

fn extract_escaped_json(
    slice: &str,
    max_bytes: usize,
    depth: usize,
    fail_redact_only: bool,
) -> Result<(String, usize), usize> {
    let bytes = slice.as_bytes();
    let limit = bytes.len().min(max_bytes);
    let mut unescaped = String::new();
    let mut json_depth: usize = 0;
    let mut in_string = false;
    let mut i = 0;

    while i < limit {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                if i + 1 >= limit {
                    return Err(i + 1);
                }
                match bytes[i + 1] {
                    b'"' => {
                        unescaped.push('"');
                        in_string = false;
                        i += 2;
                    }
                    b'\\' => {
                        if i + 3 < limit && bytes[i + 2] == b'\\' && bytes[i + 3] == b'"' {
                            unescaped.push_str("\\\"");
                            i += 4;
                        } else if i + 2 < limit && bytes[i + 2] == b'"' {
                            unescaped.push_str("\\\"");
                            i += 3;
                        } else if i + 2 < limit
                            && matches!(
                                bytes[i + 2],
                                b'n' | b'r' | b't' | b'b' | b'f' | b'/' | b'u'
                            )
                        {
                            unescaped.push('\\');
                            i += 2;
                        } else {
                            unescaped.push_str("\\\\");
                            i += 2;
                        }
                    }
                    _ => {
                        let ch = slice[i + 1..].chars().next().unwrap();
                        unescaped.push('\\');
                        unescaped.push(ch);
                        i += 1 + ch.len_utf8();
                    }
                }
            } else if b == b'"' || b == b'\n' || b == b'\r' {
                return Err(i + 1);
            } else {
                let ch = slice[i..].chars().next().unwrap();
                unescaped.push(ch);
                i += ch.len_utf8();
            }
        } else {
            match b {
                b'\\' if i + 1 < limit && bytes[i + 1] == b'"' => {
                    unescaped.push('"');
                    in_string = true;
                    i += 2;
                }
                b'{' | b'[' => {
                    json_depth += 1;
                    unescaped.push(b as char);
                    i += 1;
                }
                b'}' | b']' => {
                    if json_depth == 0 {
                        return Err(i + 1);
                    }
                    json_depth -= 1;
                    unescaped.push(b as char);
                    i += 1;
                    if json_depth == 0 {
                        return match stream_redact_json_exact(
                            &unescaped,
                            depth + 1,
                            fail_redact_only,
                        ) {
                            StreamedJsonRedact::Redacted(serialized, _) => Ok((serialized, i)),
                            StreamedJsonRedact::OverBudget => Err(MAX_FAILED_JSON_PARSE_BYTES),
                            _ => Err(i),
                        };
                    }
                }
                b'"' => {
                    return Err(i + 1);
                }
                _ => {
                    let ch = slice[i..].chars().next().unwrap();
                    unescaped.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
    }

    Err(i.max(1))
}

fn redact_yaml_block_scalars(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut pos = 0;
    let bytes = input.as_bytes();

    while pos < input.len() {
        let Some(caps) = YAML_BLOCK_HEADER_RE.captures_at(input, pos) else {
            out.push_str(&input[pos..]);
            break;
        };
        let header = caps.get(0).expect("full match");
        let is_lineno = caps.name("lineno").is_some();
        let is_diff = caps.name("diff_plus").is_some() || caps.name("diff_minus").is_some();
        let has_block_indicator = caps.name("block_ind").is_some();
        let header_is_list_item = [
            "list_lineno",
            "list_plus",
            "list_minus",
            "list_minus2",
            "list_plain",
        ]
        .into_iter()
        .any(|name| caps.name(name).is_some());
        let base_indent = ["i_lineno", "i_plus", "i_minus", "i_plain"]
            .into_iter()
            .find_map(|name| caps.name(name))
            .map_or(0, |m| m.as_str().len());
        let header_starts_with_space = !is_lineno
            && !is_diff
            && caps
                .name("i_plain")
                .is_some_and(|m| m.as_str().starts_with(' '));

        out.push_str(&input[pos..header.end()]);

        let mut cursor = header.end();
        let mut last_secret_end = header.end();

        while cursor < input.len() {
            let line_end = bytes[cursor..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(input.len(), |rel| cursor + rel);
            let next_cursor = if line_end < input.len() {
                line_end + 1
            } else {
                input.len()
            };
            let raw_line = input[cursor..line_end].trim_end_matches('\r');
            let (line, eff_base_indent) = if is_lineno {
                let stripped = if let Some(m) = LINE_NUMBER_PREFIX_RE.find(raw_line) {
                    &raw_line[m.end()..]
                } else {
                    raw_line
                };
                if let Some(rest) = stripped.strip_prefix('+') {
                    (rest, base_indent)
                } else {
                    (stripped, base_indent)
                }
            } else if is_diff {
                (
                    raw_line.strip_prefix(['+', '-', ' ']).unwrap_or(raw_line),
                    base_indent,
                )
            } else if let Some(rest) = raw_line.strip_prefix('+') {
                let eff = if header_starts_with_space {
                    base_indent.saturating_sub(1)
                } else {
                    base_indent
                };
                (rest, eff)
            } else if header_starts_with_space && let Some(rest) = raw_line.strip_prefix('-') {
                (rest, base_indent.saturating_sub(1))
            } else {
                (raw_line, base_indent)
            };
            if line.trim().is_empty() {
                cursor = next_cursor;
                continue;
            }
            let line_indent = line
                .bytes()
                .take_while(|&b| b == b' ' || b == b'\t')
                .count();
            let after_indent = &line[line_indent..];
            let is_same_indent_list_item = !has_block_indicator
                && !header_is_list_item
                && line_indent == eff_base_indent
                && (after_indent == "-"
                    || after_indent.starts_with("- ")
                    || after_indent.starts_with("-\t"));
            if line_indent > eff_base_indent || is_same_indent_list_item {
                last_secret_end = line_end;
                cursor = next_cursor;
            } else {
                break;
            }
        }

        if last_secret_end > header.end() {
            out.push_str("  [REDACTED]");
            pos = last_secret_end;
        } else {
            pos = header.end();
        }
    }

    out
}

fn json_error_byte_offset(slice: &str, line: usize, col: usize) -> usize {
    if line <= 1 {
        return col.max(1).min(slice.len());
    }
    let mut current_line = 1usize;
    let mut offset = 0usize;
    for (idx, &b) in slice.as_bytes().iter().enumerate() {
        if b == b'\n' {
            current_line += 1;
            offset = idx + 1;
            if current_line == line {
                break;
            }
        }
    }
    offset.saturating_add(col).max(1).min(slice.len())
}

fn redact_embedded_json(input: &str, depth: usize) -> String {
    let bytes = input.as_bytes();
    let last_close_brace = bytes.iter().rposition(|&b| b == b'}');
    let last_close_bracket = bytes.iter().rposition(|&b| b == b']');
    if last_close_brace.is_none() && last_close_bracket.is_none() {
        return input.to_owned();
    }
    let tail_close_end = last_close_brace
        .into_iter()
        .chain(last_close_bracket)
        .max()
        .map(|i| i + 1);

    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;
    let mut scan = 0;
    let mut failed_attempts = 0;
    let mut failed_bytes = 0;
    let mut first_failed_scan: Option<usize> = None;

    while scan < bytes.len() {
        let candidate =
            classify_embedded_json_candidate(input, scan, last_close_brace, last_close_bracket);
        if candidate == EmbeddedJsonCandidate::None {
            scan += 1;
            continue;
        }

        let sensitive_prefix = preceded_by_sensitive_label(&input[..scan]);
        let fail_redact_only = sensitive_prefix || depth >= MAX_JSON_REDACT_DEPTH;
        match candidate {
            EmbeddedJsonCandidate::None => unreachable!(),
            EmbeddedJsonCandidate::Plain => {
                match stream_redact_json_prefix(&input[scan..], depth + 1, fail_redact_only) {
                    StreamedJsonRedact::Redacted(serialized, consumed) if consumed > 0 => {
                        out.push_str(&input[cursor..scan]);
                        out.push_str(&serialized);
                        cursor = scan + consumed;
                        scan = cursor;
                        first_failed_scan = None;
                        continue;
                    }
                    StreamedJsonRedact::OverBudget => {
                        first_failed_scan.get_or_insert(scan);
                        failed_attempts += 1;
                        failed_bytes = MAX_FAILED_JSON_PARSE_BYTES;
                    }
                    StreamedJsonRedact::SyntaxError(err) => {
                        first_failed_scan.get_or_insert(scan);
                        failed_attempts += 1;
                        failed_bytes +=
                            json_error_byte_offset(&input[scan..], err.line(), err.column());
                    }
                    StreamedJsonRedact::NotContainer(consumed)
                    | StreamedJsonRedact::Redacted(_, consumed) => {
                        first_failed_scan.get_or_insert(scan);
                        failed_attempts += 1;
                        failed_bytes += consumed.max(1);
                    }
                }
            }
            EmbeddedJsonCandidate::Escaped => {
                let remaining_budget = MAX_FAILED_JSON_PARSE_BYTES
                    .saturating_sub(failed_bytes)
                    .max(1);
                match extract_escaped_json(
                    &input[scan..],
                    remaining_budget,
                    depth,
                    fail_redact_only,
                ) {
                    Ok((serialized, consumed)) if consumed > 0 => {
                        out.push_str(&input[cursor..scan]);
                        if fail_redact_only {
                            out.push_str("\\\"[REDACTED]\\\"");
                        } else if let Ok(escaped) = serde_json::to_string(&serialized)
                            && escaped.len() >= 2
                        {
                            out.push_str(&escaped[1..escaped.len() - 1]);
                        } else {
                            out.push_str("\\\"[REDACTED]\\\"");
                        }
                        cursor = scan + consumed;
                        scan = cursor;
                        first_failed_scan = None;
                        continue;
                    }
                    Ok(_) => {
                        first_failed_scan.get_or_insert(scan);
                        failed_attempts += 1;
                        failed_bytes += 1;
                    }
                    Err(bytes_scanned) => {
                        first_failed_scan.get_or_insert(scan);
                        failed_attempts += 1;
                        failed_bytes += bytes_scanned.max(1);
                    }
                }
            }
        }

        if failed_attempts >= MAX_FAILED_JSON_ATTEMPTS
            || failed_bytes >= MAX_FAILED_JSON_PARSE_BYTES
        {
            let fail_start = first_failed_scan.unwrap_or(scan);
            if let Some(end) = tail_close_end
                && end > fail_start
            {
                out.push_str(&input[cursor..fail_start]);
                out.push_str("[REDACTED]");
                cursor = end;
            }
            break;
        }
        scan += 1;
    }

    if cursor == 0 {
        return input.to_owned();
    }
    out.push_str(&input[cursor..]);
    out
}

fn is_pem_base64_line(raw_line: &str) -> bool {
    let t = raw_line.trim_matches(|c| matches!(c, ' ' | '\t' | '\r'));
    if t.is_empty() {
        return false;
    }
    let without_pad = t.trim_end_matches('=');
    let pad_len = t.len() - without_pad.len();
    if pad_len > 2 || without_pad.is_empty() {
        return false;
    }
    without_pad
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
}

fn is_pem_header_line(raw_line: &str) -> bool {
    let t = raw_line.trim_matches(|c| matches!(c, ' ' | '\t' | '\r'));
    t.starts_with("Proc-Type:") || t.starts_with("DEK-Info:")
}

fn redact_orphan_pem_end_blocks(input: &str) -> std::borrow::Cow<'_, str> {
    const END_PREFIX: &str = "-----END ";
    const MARKER_SUFFIX: &str = "-----";
    const TRUNC_MARKER: &str = "[truncated]";

    if !input.contains(END_PREFIX) {
        return std::borrow::Cow::Borrowed(input);
    }

    #[derive(Default)]
    struct PemScanState {
        has_trunc: bool,
        seg_floor: usize,
        first_non_ws_since_floor: Option<usize>,
        header_start: Option<usize>,
        header_blank_seen: bool,
        body_start: usize,
        body_lines: usize,
        body_attached_header_start: Option<usize>,
        total_b64_chars: usize,
        has_pad: bool,
        has_non_lowercase: bool,
    }

    impl PemScanState {
        #[inline]
        fn reset_pem_run(&mut self) {
            self.header_start = None;
            self.header_blank_seen = false;
            self.body_start = 0;
            self.body_lines = 0;
            self.body_attached_header_start = None;
            self.total_b64_chars = 0;
            self.has_pad = false;
            self.has_non_lowercase = false;
        }

        #[inline]
        fn reset_body(&mut self) {
            self.body_start = 0;
            self.body_lines = 0;
            self.body_attached_header_start = None;
            self.total_b64_chars = 0;
            self.has_pad = false;
            self.has_non_lowercase = false;
        }

        #[inline]
        fn mark_non_ws(&mut self, pos: usize) {
            if self.first_non_ws_since_floor.is_none() {
                self.first_non_ws_since_floor = Some(pos);
            }
        }
    }

    let len = input.len();
    let mut state = PemScanState::default();
    let mut next_trunc = input.find(TRUNC_MARKER);
    let mut out: Option<String> = None;
    let mut flushed = 0usize;
    let mut pos = 0usize;

    while pos < len {
        // Find the end of the current physical line (excluding '\n').
        let line_content_end = match input[pos..].find('\n') {
            Some(rel) => pos + rel,
            None => len,
        };
        let next_line_pos = if line_content_end < len {
            line_content_end + 1
        } else {
            len
        };

        // Process the line in segments split at any `[truncated]` markers on this line.
        let mut seg_start = pos;
        while seg_start <= line_content_end {
            let trunc_on_line = next_trunc.filter(|&t| t < line_content_end);
            let seg_end = trunc_on_line.unwrap_or(line_content_end);
            let raw_seg = &input[seg_start..seg_end];

            if !raw_seg.is_empty() || trunc_on_line.is_none() {
                let trimmed_start = raw_seg.trim_start();
                let mut matched_end_marker = false;

                if let Some(after_prefix) = trimmed_start.strip_prefix(END_PREFIX)
                    && let Some(rel_close) = after_prefix.find(MARKER_SUFFIX)
                {
                    let label = &after_prefix[..rel_close];
                    let valid_label = !label.is_empty()
                        && label
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b' ');
                    if valid_label {
                        matched_end_marker = true;
                        let end_pos = seg_start + (raw_seg.len() - trimmed_start.len());
                        let marker_end =
                            end_pos + END_PREFIX.len() + rel_close + MARKER_SUFFIX.len();
                        let is_private_key = label.contains("PRIVATE KEY");

                        if is_private_key || state.has_trunc {
                            let block_start = if state.body_lines > 0 {
                                state.body_attached_header_start.unwrap_or(state.body_start)
                            } else {
                                seg_start
                            };
                            let directly_after_truncation = state.has_trunc
                                && state
                                    .first_non_ws_since_floor
                                    .is_none_or(|first| first >= block_start);
                            let has_pem_body = state.body_lines > 0
                                && (directly_after_truncation
                                    || (state.has_non_lowercase
                                        && (state.total_b64_chars >= 16
                                            || (state.has_pad && state.total_b64_chars >= 4))));

                            if has_pem_body || directly_after_truncation {
                                let redact_start = if directly_after_truncation {
                                    state.seg_floor
                                } else {
                                    block_start
                                };
                                let newlines = input[redact_start..marker_end]
                                    .bytes()
                                    .filter(|&b| b == b'\n')
                                    .count();
                                let buf = out.get_or_insert_with(|| String::with_capacity(len));
                                buf.push_str(&input[flushed..redact_start]);
                                buf.push_str("[REDACTED PEM]");
                                for _ in 0..newlines {
                                    buf.push('\n');
                                }
                                flushed = marker_end;
                                state.mark_non_ws(redact_start);
                            } else {
                                state.mark_non_ws(seg_start);
                            }
                        } else {
                            state.mark_non_ws(seg_start);
                        }
                        state.reset_pem_run();
                    }
                }

                if !matched_end_marker {
                    if raw_seg.trim().is_empty() {
                        state.reset_body();
                        if state.header_start.is_some() && !state.header_blank_seen {
                            state.header_blank_seen = true;
                        } else {
                            state.header_start = None;
                            state.header_blank_seen = false;
                        }
                    } else if is_pem_base64_line(raw_seg) {
                        let trimmed = raw_seg.trim_matches(|c| matches!(c, ' ' | '\t' | '\r'));
                        if state.body_lines == 0 {
                            state.body_start = seg_start;
                            state.body_attached_header_start = state.header_start;
                            state.header_start = None;
                            state.header_blank_seen = false;
                        }
                        state.body_lines += 1;
                        state.total_b64_chars += trimmed.len();
                        if trimmed.ends_with('=') {
                            state.has_pad = true;
                        }
                        if trimmed.bytes().any(|b| {
                            b.is_ascii_uppercase()
                                || b.is_ascii_digit()
                                || matches!(b, b'+' | b'/' | b'=')
                        }) {
                            state.has_non_lowercase = true;
                        }
                        state.mark_non_ws(seg_start);
                    } else if is_pem_header_line(raw_seg) {
                        state.reset_body();
                        if state.header_start.is_none() || state.header_blank_seen {
                            state.header_start = Some(seg_start);
                            state.header_blank_seen = false;
                        }
                        state.mark_non_ws(seg_start);
                    } else {
                        state.reset_pem_run();
                        state.mark_non_ws(seg_start);
                    }
                }
            }

            if let Some(trunc_pos) = trunc_on_line {
                let after_trunc = trunc_pos + TRUNC_MARKER.len();
                state.has_trunc = true;
                state.reset_pem_run();
                state.first_non_ws_since_floor = None;
                next_trunc = input[after_trunc..]
                    .find(TRUNC_MARKER)
                    .map(|rel| after_trunc + rel);
                if after_trunc == line_content_end && line_content_end < len {
                    // `[truncated]` is immediately followed by `'\n'`: advance floor past `'\n'`.
                    state.seg_floor = next_line_pos;
                    break;
                }
                state.seg_floor = after_trunc;
                seg_start = after_trunc;
                if seg_start == line_content_end {
                    break;
                }
            } else {
                break;
            }
        }

        pos = next_line_pos;
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[flushed..]);
            std::borrow::Cow::Owned(buf)
        }
        None => std::borrow::Cow::Borrowed(input),
    }
}

fn redact_secrets_regexes(input: &str) -> String {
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
    let s = redact_orphan_pem_end_blocks(&s);
    let s = redact_yaml_block_scalars(&s);
    let s = ESCAPED_YAML_BLOCK_SCALAR_RE.replace_all(&s, "${1}  [REDACTED]");
    let s = YAML_ENV_VAR_RE.replace_all(&s, "${1}[REDACTED]");
    let s = JSON_ENV_VAR_RE.replace_all(&s, "${1}[REDACTED]");
    let s = SETDEFAULT_RE.replace_all(&s, "${1}[REDACTED]");
    let s = HIGH_ENTROPY_HEADER_RE.replace_all(&s, "${1}[REDACTED]");
    let s = URL_USERPASS_RE.replace_all(&s, "${1}[REDACTED]@");
    let s = URL_USERONLY_RE.replace_all(&s, "${1}[REDACTED]@");
    let s = AUTH_HEADER_RE.replace_all(&s, replace_named_prefix);
    let s = AWS_SIGV4_RE.replace_all(&s, "${1}[REDACTED]");
    let s = BEARER_RE.replace_all(&s, "Bearer [REDACTED]");
    let s = COOKIE_RE.replace_all(&s, replace_named_prefix);
    let s = CLI_PASSWORD_RE.replace_all(&s, "${1}[REDACTED]");
    let s = DB_CLI_PASS_RE.replace_all(&s, "${1}[REDACTED]");
    let s = CURL_USER_RE.replace_all(&s, "${1}[REDACTED]");
    let s = PROVIDER_PREFIX_RE.replace_all(&s, "${1}[REDACTED]");
    let s = GENERIC_ASSIGN_RE.replace_all(&s, replace_named_prefix);
    let s = JWT_RE.replace_all(&s, "${1}[REDACTED JWT]");
    let s = SK_KEY_RE.replace_all(&s, "${1}[REDACTED]");
    let s = GITHUB_TOKEN_RE.replace_all(&s, "${1}[REDACTED]");
    let s = AWS_KEY_RE.replace_all(&s, "${1}[REDACTED]");
    s.into_owned()
}

fn redact_secrets_with_depth(input: &str, depth: usize) -> String {
    let trimmed = input.trim();
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        let fail_redact_only = depth >= MAX_JSON_REDACT_DEPTH;
        match stream_redact_json_exact(trimmed, depth + 1, fail_redact_only) {
            StreamedJsonRedact::Redacted(serialized, _) => {
                return serialized;
            }
            StreamedJsonRedact::OverBudget => {
                // Fail closed when a dense standalone JSON payload exceeds the streaming
                // container or output budget rather than allocating unbounded memory.
                return "[REDACTED]".to_owned();
            }
            StreamedJsonRedact::NotContainer(_) | StreamedJsonRedact::SyntaxError(_) => {}
        }
    }
    let with_embedded_json = redact_embedded_json(input, depth);
    redact_secrets_regexes(&with_embedded_json)
}

/// Redacts secrets, tokens, passwords, private keys, and credentials from `input`.
///
/// Uses Rust's linear-time `regex` crate to prevent catastrophic backtracking on untrusted input.
/// JSON-encoded object/array strings are recursively parsed and redacted up to a bounded depth.
/// PEM blocks are replaced with `[REDACTED PEM]` while preserving the original line count.
pub fn redact_secrets(input: &str) -> String {
    redact_secrets_with_depth(input, 0)
}

fn redact_json_value_with_depth(v: &Value, depth: usize) -> Value {
    match v {
        Value::String(s) => Value::String(redact_secrets_with_depth(s, depth)),
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            let mut redact_next_string = false;
            for item in items {
                if redact_next_string {
                    redact_next_string = false;
                    if item.is_string() {
                        out.push(Value::String("[REDACTED]".to_owned()));
                        continue;
                    }
                }
                if item.as_str().is_some_and(is_secret_cli_flag) {
                    redact_next_string = true;
                }
                out.push(redact_json_value_with_depth(item, depth));
            }
            Value::Array(out)
        }
        Value::Object(map) => {
            let sensitive_env_entry = map.iter().any(|(k, val)| {
                (k.eq_ignore_ascii_case("name") || k.eq_ignore_ascii_case("key"))
                    && val.as_str().is_some_and(is_sensitive_json_key)
            });
            let mut out = Map::with_capacity(map.len());
            for (k, val) in map {
                let is_sensitive = is_sensitive_json_key_for_value(k, val)
                    || (sensitive_env_entry && k.eq_ignore_ascii_case("value"));
                let redacted_val = if is_sensitive {
                    match val {
                        Value::Null => Value::Null,
                        _ => Value::String("[REDACTED]".to_owned()),
                    }
                } else {
                    redact_json_value_with_depth(val, depth)
                };
                out.insert(k.clone(), redacted_val);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Recursively redacts secrets from a `serde_json::Value`, redacting all non-null values under
/// sensitive keys directly, redacting `"value"` in env-var-style `{"name": "<sensitive>", "value": ...}`
/// objects, and running [`redact_secrets`] on all other string values.
pub fn redact_json_value(v: &Value) -> Value {
    redact_json_value_with_depth(v, 0)
}

/// Returns a copy of `req` with secrets redacted from `goal`, every `candidate.preview`, and
/// `candidate.role`, recomputing `content_key` from the redacted preview.
pub fn redact_score_request(req: &ScoreRequest) -> ScoreRequest {
    ScoreRequest {
        goal: redact_secrets(&req.goal),
        candidates: req
            .candidates
            .iter()
            .map(|c| {
                let preview = redact_secrets(&c.preview);
                ScoreCandidate {
                    id: c.id.clone(),
                    content_key: super::fnv1a_64(&preview),
                    preview,
                    tokens: c.tokens,
                    role: redact_secrets(&c.role),
                    is_mutating: c.is_mutating,
                    has_error: c.has_error,
                    position_ratio: c.position_ratio,
                }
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
        assert!(out.contains("Authorization: [REDACTED]"));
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
                role: "assistant PASSWORD=role-secret".to_owned(),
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
        assert!(!redacted.candidates[0].role.contains("role-secret"));
        assert!(redacted.candidates[0].role.contains("PASSWORD=[REDACTED]"));
        assert_eq!(redacted.candidates[0].id, "g0");
        assert_ne!(redacted.candidates[0].content_key, 42);
        assert_eq!(
            redacted.candidates[0].content_key,
            crate::scoring::fnv1a_64(&redacted.candidates[0].preview)
        );
    }

    #[test]
    fn redacts_nested_json_values_and_sensitive_keys() {
        let val = json!({
            "goal": "Bearer tok_1234567890abcdef",
            "blocks": [{"text": "AWS=AKIAIOSFODNN7EXAMPLE"}],
            "password": "plain-json-password",
            "client_secret": "plain-client-secret",
            "api_key": "plain-api-key",
            "Authorization": "Basic dXNlcjpwYXNz",
            "Cookie": "sid=cookie-secret",
            "x-api-key": "header-key-secret",
            "token": "plain-token-val",
            "pass": "plain-pass-val",
            "key": "plain-key-val",
            "custom_secret": "nested-custom-secret",
            "nested_credentials": {
                "refresh_token": "nested-refresh-secret",
                "safe_note": "ok"
            },
            "session_id": "sess-12345",
            "tokens": 420,
            "count": 3,
            "ok": true
        });
        let out = redact_json_value(&val);
        assert_eq!(out["goal"], "Bearer [REDACTED]");
        assert_eq!(out["blocks"][0]["text"], "AWS=[REDACTED]");
        assert_eq!(out["password"], "[REDACTED]");
        assert_eq!(out["client_secret"], "[REDACTED]");
        assert_eq!(out["api_key"], "[REDACTED]");
        assert_eq!(out["Authorization"], "[REDACTED]");
        assert_eq!(out["Cookie"], "[REDACTED]");
        assert_eq!(out["x-api-key"], "[REDACTED]");
        assert_eq!(out["token"], "[REDACTED]");
        assert_eq!(out["pass"], "[REDACTED]");
        assert_eq!(out["key"], "[REDACTED]");
        assert_eq!(out["custom_secret"], "[REDACTED]");
        assert_eq!(out["nested_credentials"], "[REDACTED]");
        // Must NOT redact session_id or tokens count.
        assert_eq!(out["session_id"], "sess-12345");
        assert_eq!(out["tokens"], 420);
        assert_eq!(out["count"], 3);
        assert_eq!(out["ok"], true);
    }

    #[test]
    fn redacts_json_shaped_and_escaped_json_strings() {
        let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let input = format!(
            r#"{{"password": "json-pw-1", "Authorization":"Basic dXNlcjpwYXNz", "Cookie":"sid=cook1"}} \
\"client_secret\": \"esc-secret-1\" \
\"Authorization\": \"Basic ZXNjOnBhc3M=\" \
\"Cookie\": \"sid=esc-cook\" \
\nsk-1234567890abcdefghij \
\nghp_1234567890abcdefghij123456 \
\nAKIAIOSFODNN7EXAMPLE \
\n{jwt} \
\nX-Custom-Auth: QWxhZGRpbjpvcGVuIHNlc2FtZSBhYmNkZWZnaGlqa2xtbm9wcXJzdA=="#
        );
        let out = redact_secrets(&input);
        for leaked in [
            "json-pw-1",
            "dXNlcjpwYXNz",
            "sid=cook1",
            "esc-secret-1",
            "ZXNjOnBhc3M=",
            "sid=esc-cook",
            "sk-1234567890abcdefghij",
            "ghp_1234567890abcdefghij123456",
            "AKIAIOSFODNN7EXAMPLE",
            "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            "QWxhZGRpbjpvcGVuIHNlc2FtZSBhYmNkZWZnaGlqa2xtbm9wcXJzdA==",
        ] {
            assert!(
                !out.contains(leaked),
                "expected '{leaked}' to be redacted, got: {out}"
            );
        }
        assert!(out.contains(r"\n[REDACTED]"));
        assert!(out.contains(r"\n[REDACTED JWT]"));
    }

    #[test]
    fn redacts_all_plaintext_secret_shapes() {
        let input = concat!(
            "X-Auth-Token: Bearer x_auth_bearer_secret\n",
            "redis://:redis_empty_user_pass@redis.example.com:6379/0\n",
            "https://url_token_only@git.example.com/org/repo\n",
            "postgres://pg_token_only@db.example.com/app\n",
            "mongodb://mongo_token_only@db.example.com/app\n",
            "amqp://amqp_token_only@mq.example.com/vhost\n",
            "Authorization: token auth_tok_secret\n",
            "Authorization: ApiKey auth_apikey_secret\n",
            "Authorization: OAuth auth_oauth_secret\n",
            "cli --token cli_tok_secret --api-key cli_apikey_secret --secret cli_sec_val --auth cli_auth_val --auth-token cli_authtok_val\n",
            "password := \"go_walrus_secret\"\n",
            "password => 'php_arrow_secret'\n",
            "const password: string = \"ts_typed_secret\"\n",
            "PASSWORD=\"ab\\\"escaped_inner_secret\"\n",
            "PASSWORD=\"first truncated_unclosed_secret\n",
            "password: |\n  yaml_block_secret_line1\n  yaml_block_secret_line2\n",
            "xoxa-1234567890 xoxr-1234567890 xoxe-1234567890\n",
        );
        let out = redact_secrets(input);
        for leaked in [
            "x_auth_bearer_secret",
            "redis_empty_user_pass",
            "url_token_only",
            "pg_token_only",
            "mongo_token_only",
            "amqp_token_only",
            "auth_tok_secret",
            "auth_apikey_secret",
            "auth_oauth_secret",
            "cli_tok_secret",
            "cli_apikey_secret",
            "cli_sec_val",
            "cli_auth_val",
            "cli_authtok_val",
            "go_walrus_secret",
            "php_arrow_secret",
            "ts_typed_secret",
            "escaped_inner_secret",
            "truncated_unclosed_secret",
            "yaml_block_secret_line1",
            "yaml_block_secret_line2",
            "xoxa-1234567890",
            "xoxr-1234567890",
            "xoxe-1234567890",
        ] {
            assert!(
                !out.contains(leaked),
                "expected '{leaked}' to be redacted, got:\n{out}"
            );
        }
        assert!(out.contains("redis://:[REDACTED]@redis.example.com:6379/0"));
        assert!(out.contains("https://[REDACTED]@git.example.com/org/repo"));
    }

    #[test]
    fn redacts_arbitrary_authorization_headers_and_sigv4_signatures() {
        let input = concat!(
            "Authorization: raw_unschemed_secret_val\n",
            "curl -H 'Authorization: curl_single_quoted_secret' https://example.com\n",
            "curl -H \"Authorization: curl_double_quoted_secret\" https://example.com\n",
            "{\"Authorization\":\"json_auth_secret_val\"}\n",
            "Authorization: Digest username=\"a\", realm=\"r\", response=\"digest_resp_secret\"\n",
            "Authorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20270101/us-east-1/s3/aws4_request, SignedHeaders=host, Signature=0123456789abcdef0123456789abcdef\n",
            "https://s3.example.com/bucket/key?X-Amz-Signature=fedcba9876543210fedcba9876543210&foo=bar\n",
            "Signature=abcdef0123456789abcdef0123456789\n",
        );
        let out = redact_secrets(input);
        for leaked in [
            "raw_unschemed_secret_val",
            "curl_single_quoted_secret",
            "curl_double_quoted_secret",
            "json_auth_secret_val",
            "digest_resp_secret",
            "0123456789abcdef0123456789abcdef",
            "fedcba9876543210fedcba9876543210",
            "abcdef0123456789abcdef0123456789",
        ] {
            assert!(
                !out.contains(leaked),
                "expected '{leaked}' to be redacted, got:\n{out}"
            );
        }
        assert!(out.contains("curl -H 'Authorization: [REDACTED]' https://example.com"));
        assert!(out.contains("curl -H \"Authorization: [REDACTED]\" https://example.com"));
        assert!(out.contains("{\"Authorization\":\"[REDACTED]\"}"));
        assert!(out.contains("X-Amz-Signature=[REDACTED]&foo=bar"));
        assert!(out.contains("Signature=[REDACTED]"));
    }

    #[test]
    fn redacts_nested_json_objects_arrays_and_env_var_pairs() {
        let val = json!({
            "credentials": {"user": "alice", "value": "nested_cred_secret"},
            "password": ["one two", "array_pw_secret"],
            "secrets": {"db": "one two db_secret"},
            "api_key": null,
            "env": [
                {"name": "API_KEY", "value": "env_api_key_secret"},
                {"key": "DB_PASSWORD", "value": "env_db_pw_secret"},
                {"name": "APP_ENV", "value": "production"}
            ]
        });
        let out = redact_json_value(&val);
        assert_eq!(out["credentials"], "[REDACTED]");
        assert_eq!(out["password"], "[REDACTED]");
        assert_eq!(out["secrets"], "[REDACTED]");
        assert_eq!(out["api_key"], Value::Null);
        assert_eq!(out["env"][0]["value"], "[REDACTED]");
        assert_eq!(out["env"][1]["value"], "[REDACTED]");
        assert_eq!(out["env"][2]["value"], "production");

        let rendered = out.to_string();
        for leaked in [
            "nested_cred_secret",
            "array_pw_secret",
            "db_secret",
            "env_api_key_secret",
            "env_db_pw_secret",
        ] {
            assert!(!rendered.contains(leaked), "leaked '{leaked}': {rendered}");
        }
    }

    #[test]
    fn redacts_recursive_json_encoded_strings_and_yaml_block_scalars() {
        // OpenAI write_file tool call with JSON-encoded `arguments` containing a YAML block scalar.
        let tool_call = json!({
            "type": "function_call",
            "name": "write_file",
            "arguments": serde_json::to_string(&json!({
                "path": "config.yaml",
                "content": "password: |\n  yaml_in_json_secret_1\n\n  yaml_in_json_secret_2\n- api_key: |\n  yaml_list_secret\n"
            })).unwrap()
        });
        let redacted_call = redact_json_value(&tool_call);
        let call_str = redacted_call.to_string();
        for leaked in [
            "yaml_in_json_secret_1",
            "yaml_in_json_secret_2",
            "yaml_list_secret",
        ] {
            assert!(!call_str.contains(leaked), "leaked '{leaked}': {call_str}");
        }

        // Direct JSON-encoded string passed to redact_secrets (multi-level).
        let nested_json_str = serde_json::to_string(&json!({
            "outer": serde_json::to_string(&json!({
                "credentials": {"token": "deep_json_secret"},
                "content": "secret_key: |\n  deep_yaml_line1\n\n  deep_yaml_line2"
            })).unwrap()
        }))
        .unwrap();
        let redacted_nested = redact_secrets(&nested_json_str);
        assert!(!redacted_nested.contains("deep_json_secret"));
        assert!(!redacted_nested.contains("deep_yaml_line1"));
        assert!(!redacted_nested.contains("deep_yaml_line2"));

        // Plain YAML block scalar with blank line and list-item prefix.
        let yaml = "db:\n  - password: |\n      line_one_secret\n\n      line_two_secret\n  host: db.example.com\n";
        let redacted_yaml = redact_secrets(yaml);
        assert!(!redacted_yaml.contains("line_one_secret"));
        assert!(!redacted_yaml.contains("line_two_secret"));
        assert!(redacted_yaml.contains("host: db.example.com"));

        // Escaped YAML block scalar inside non-JSON text.
        let escaped_yaml = r"log: password: |\n  escaped_yaml_secret_1\n\n  escaped_yaml_secret_2";
        let redacted_escaped = redact_secrets(escaped_yaml);
        assert!(!redacted_escaped.contains("escaped_yaml_secret_1"));
        assert!(!redacted_escaped.contains("escaped_yaml_secret_2"));
    }

    #[test]
    fn redacts_subscript_and_typed_go_assignments() {
        let input = concat!(
            "os.environ[\"API_KEY\"] = \"py_environ_secret\"\n",
            "config['password'] = 'py_dict_secret'\n",
            "var password string = \"go_typed_secret\"\n",
            "if token == \"eq_compare_secret\" {\n",
        );
        let out = redact_secrets(input);
        for leaked in [
            "py_environ_secret",
            "py_dict_secret",
            "go_typed_secret",
            "eq_compare_secret",
        ] {
            assert!(
                !out.contains(leaked),
                "expected '{leaked}' to be redacted, got:\n{out}"
            );
        }
        assert!(out.contains("os.environ[\"API_KEY\"] = [REDACTED]"));
        assert!(out.contains("config['password'] = [REDACTED]"));
        assert!(out.contains("var password = [REDACTED]"));
        assert!(out.contains("if token == [REDACTED]"));
    }

    #[test]
    fn redacts_embedded_json_in_command_output_jsonl_and_logs() {
        let cmd_out =
            "$ cat c.json\n{\"credentials\":{\"user\":\"a\",\"value\":\"cmd_secret_val\"}}";
        let out = redact_secrets(cmd_out);
        assert!(
            !out.contains("cmd_secret_val"),
            "leaked cmd_secret_val: {out}"
        );
        assert!(out.contains("$ cat c.json\n"));
        assert!(out.contains("[REDACTED]"));

        let jsonl = "{\"a\":1}\n{\"name\":\"API_KEY\",\"value\":\"jsonl_api_secret\"}";
        let out_jsonl = redact_secrets(jsonl);
        assert!(
            !out_jsonl.contains("jsonl_api_secret"),
            "leaked jsonl_api_secret: {out_jsonl}"
        );
        assert!(out_jsonl.contains("{\"a\":1}"));
        assert!(out_jsonl.contains("[REDACTED]"));

        let log_arr = "out: {\"password\":[\"one two\",\"arr_pw_secret\"]}";
        let out_arr = redact_secrets(log_arr);
        assert!(
            !out_arr.contains("arr_pw_secret"),
            "leaked arr_pw_secret: {out_arr}"
        );
        assert!(!out_arr.contains("one two"), "leaked one two: {out_arr}");
        assert!(out_arr.contains("out: "));

        let log_obj = "out: {\"secrets\":{\"db\":\"one two db_obj_secret\"}}";
        let out_obj = redact_secrets(log_obj);
        assert!(
            !out_obj.contains("db_obj_secret"),
            "leaked db_obj_secret: {out_obj}"
        );
        assert!(!out_obj.contains("one two"), "leaked one two: {out_obj}");

        // 6-layer nested JSON encoding must redact at depth limit instead of leaking.
        let mut layered = json!({"credentials": {"value": "six_layer_secret"}}).to_string();
        for _ in 0..6 {
            layered = json!({"wrap": layered}).to_string();
        }
        let out_layered = redact_secrets(&layered);
        assert!(
            !out_layered.contains("six_layer_secret"),
            "leaked six_layer_secret in 6-layer JSON: {out_layered}"
        );
        assert!(out_layered.contains("[REDACTED]"));
    }

    #[test]
    fn redacts_line_numbered_annotated_quoted_and_credential_yaml_block_scalars() {
        let input = concat!(
            "     1\tpassword: |\n     2\t  tab_lineno_secret_1\n     3\t  tab_lineno_secret_2\n     4\thost: ok.example.com\n",
            "12: password: |\n13:   colon_lineno_secret\n14: host: ok2.example.com\n",
            "  1 | password: |\n  2 |   pipe_lineno_secret\n  3 | host: ok3.example.com\n",
            "password: |2\n  indent_ind_secret_1\n",
            "password: |-2\n  indent_ind_secret_2\n",
            "password: |+2\n  indent_ind_secret_3\n",
            "password: >2-\n  indent_ind_secret_4\n",
            "password: | # trailing comment\n  comment_block_secret\n",
            "\"password\": |\n  dq_key_block_secret\n",
            "'password': |\n  sq_key_block_secret\n",
            "credentials: |\n  creds_block_secret\n",
            "credential: >-\n  cred_singular_secret\n",
        );
        let out = redact_secrets(input);
        for leaked in [
            "tab_lineno_secret_1",
            "tab_lineno_secret_2",
            "colon_lineno_secret",
            "pipe_lineno_secret",
            "indent_ind_secret_1",
            "indent_ind_secret_2",
            "indent_ind_secret_3",
            "indent_ind_secret_4",
            "comment_block_secret",
            "dq_key_block_secret",
            "sq_key_block_secret",
            "creds_block_secret",
            "cred_singular_secret",
        ] {
            assert!(
                !out.contains(leaked),
                "expected '{leaked}' to be redacted, got:\n{out}"
            );
        }
        assert!(out.contains("host: ok.example.com"));
        assert!(out.contains("host: ok2.example.com"));
        assert!(out.contains("host: ok3.example.com"));

        // Escaped \n variants
        let escaped = concat!(
            r#"log: 1\tpassword: |\n2\t  esc_lineno_secret"#,
            "\n",
            r#"log: password: |2\n  esc_indent_secret"#,
            "\n",
            r#"log: password: |-2\n  esc_chomp_indent_secret"#,
            "\n",
            r#"log: password: | # note\n  esc_comment_secret"#,
            "\n",
            r#"log: \"password\": |\n  esc_quoted_key_secret"#,
            "\n",
            r#"log: credentials: |\n  esc_creds_secret"#,
        );
        let out_esc = redact_secrets(escaped);
        for leaked in [
            "esc_lineno_secret",
            "esc_indent_secret",
            "esc_chomp_indent_secret",
            "esc_comment_secret",
            "esc_quoted_key_secret",
            "esc_creds_secret",
        ] {
            assert!(
                !out_esc.contains(leaked),
                "expected escaped '{leaked}' to be redacted, got:\n{out_esc}"
            );
        }
    }

    #[test]
    fn redacts_should_fix_shapes_auth_k8s_env_multiword_rust_lifetime_and_setdefault() {
        let input = concat!(
            "headers[\"Authorization\"] = \"header_auth_subscript_secret\"\n",
            "Authorization=raw_auth_eq_secret\n",
            "- name: API_KEY\n  value: k8s_env_secret_1\n",
            "  1\t- name: \"DB_PASSWORD\"\n  2\t  value: \"k8s_env_secret_2\"\n",
            "password: one two multiword_secret_val\n",
            "const API_KEY: &'static str = \"rust_lifetime_secret\";\n",
            "os.environ.setdefault(\"API_KEY\", \"py_setdefault_secret\")\n",
        );
        let out = redact_secrets(input);
        for leaked in [
            "header_auth_subscript_secret",
            "raw_auth_eq_secret",
            "k8s_env_secret_1",
            "k8s_env_secret_2",
            "multiword_secret_val",
            "rust_lifetime_secret",
            "py_setdefault_secret",
        ] {
            assert!(
                !out.contains(leaked),
                "expected '{leaked}' to be redacted, got:\n{out}"
            );
        }
        assert!(out.contains("headers[\"Authorization\"] = [REDACTED]"));
        assert!(out.contains("Authorization=[REDACTED]"));
        assert!(out.contains("value: [REDACTED]"));
        assert!(out.contains("password: [REDACTED]"));
        assert!(out.contains("const API_KEY: &'static str = [REDACTED];"));
        assert!(out.contains("os.environ.setdefault(\"API_KEY\", [REDACTED])"));
    }

    #[test]
    fn embedded_json_scanner_is_linear_on_hostile_braces() {
        let hostile = "{".repeat(10_000);
        // Warm one-time LazyLock regex initialization before timing the parser path.
        let _ = redact_secrets("warmup");

        let started = std::time::Instant::now();
        let out = redact_secrets(&hostile);
        let elapsed = started.elapsed();
        assert_eq!(out.len(), hostile.len());
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "hostile braces took {elapsed:?}"
        );

        let hostile_paired = format!("{}{}", "{\"a\":".repeat(5_000), "}".repeat(5_000));
        let started2 = std::time::Instant::now();
        let _ = redact_secrets(&hostile_paired);
        let elapsed2 = started2.elapsed();
        assert!(
            elapsed2 < std::time::Duration::from_secs(1),
            "hostile paired braces took {elapsed2:?}"
        );
    }

    #[test]
    fn r4_1_redacts_unquoted_values_with_punctuation_and_backslashes() {
        let cases = [
            ("password: abc,X_COMMA_SECRET", "X_COMMA_SECRET"),
            ("password: abc&X_AMP_SECRET", "X_AMP_SECRET"),
            ("password: abc;X_SEMI_SECRET", "X_SEMI_SECRET"),
            ("password: abc}X_BRACE_SECRET", "X_BRACE_SECRET"),
            ("password: abc|X_PIPE_SECRET", "X_PIPE_SECRET"),
            (r"password: abc\nX_BSLASH_SECRET", "X_BSLASH_SECRET"),
            ("api_keys: [\"k1\",\"X_ARRAY_SECRET\"]", "X_ARRAY_SECRET"),
            ("api_keys: [\"k1\",\"X_UNCLOSED_ARR", "X_UNCLOSED_ARR"),
            ("password=abc,X_EQ_COMMA", "X_EQ_COMMA"),
            ("password=abc&X_EQ_AMP", "X_EQ_AMP"),
            ("password=abc;X_EQ_SEMI", "X_EQ_SEMI"),
            ("secrets={\"db\":\"one two X_UNCLOSED_OBJ", "X_UNCLOSED_OBJ"),
        ];
        for (input, secret) in cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "R4-1 leaked '{secret}' from '{input}', got: {out}"
            );
            assert!(
                out.contains("[REDACTED]"),
                "expected [REDACTED] for '{input}', got: {out}"
            );
        }
        let arr_out = redact_secrets("api_keys: [\"k1\",\"X_ARRAY_SECRET\"]");
        assert!(
            !arr_out.contains("k1"),
            "leaked k1 from api_keys: {arr_out}"
        );
    }

    #[test]
    fn r4_2_redacts_next_line_indented_secret_values_without_eating_siblings() {
        let direct = redact_secrets("password:\n  NEXTLINE_SECRET_VAL");
        assert!(
            !direct.contains("NEXTLINE_SECRET_VAL"),
            "R4-2 leaked next-line secret: {direct}"
        );
        assert!(direct.contains("[REDACTED]"));

        let with_sibling = redact_secrets(
            "password:\n  NEXTLINE_SECRET_1\n  NEXTLINE_SECRET_2\nhost: safe.example.com\n",
        );
        assert!(!with_sibling.contains("NEXTLINE_SECRET_1"));
        assert!(!with_sibling.contains("NEXTLINE_SECRET_2"));
        assert!(
            with_sibling.contains("host: safe.example.com"),
            "ate sibling key: {with_sibling}"
        );

        let empty_val_sibling = redact_secrets("password:\nhost: safe.example.com\n");
        assert!(
            empty_val_sibling.contains("host: safe.example.com"),
            "ate same-indent sibling after empty password: {empty_val_sibling}"
        );

        let req = ScoreRequest {
            goal: "debug:\npassword:\n  GOAL_NEXTLINE_SECRET".to_owned(),
            candidates: Vec::new(),
        };
        let redacted_req = redact_score_request(&req);
        assert!(
            !redacted_req.goal.contains("GOAL_NEXTLINE_SECRET"),
            "R4-2 leaked in ScoreRequest.goal: {}",
            redacted_req.goal
        );
    }

    #[test]
    fn r4_3_redacts_entire_inline_json_after_sensitive_label() {
        let c1 = redact_secrets(r#"credentials: {"user":"alice_cred","value":"CRED_JSON_SECRET"}"#);
        assert!(
            !c1.contains("alice_cred"),
            "leaked user in credentials: {c1}"
        );
        assert!(
            !c1.contains("CRED_JSON_SECRET"),
            "leaked value in credentials: {c1}"
        );
        assert!(c1.contains("credentials: [REDACTED]"), "got: {c1}");

        let c2 = redact_secrets(r#"secrets={"db":"one two DB_SECRETS_VAL"}"#);
        assert!(!c2.contains("one two"), "leaked db prefix in secrets: {c2}");
        assert!(
            !c2.contains("DB_SECRETS_VAL"),
            "leaked db secret in secrets: {c2}"
        );
        assert!(c2.contains("secrets=[REDACTED]"), "got: {c2}");

        let c3 = redact_secrets(r#"api_keys: ["k1_secret","k2_secret"]"#);
        assert!(!c3.contains("k1_secret"), "leaked k1_secret: {c3}");
        assert!(!c3.contains("k2_secret"), "leaked k2_secret: {c3}");
        assert!(c3.contains("api_keys: [REDACTED]"), "got: {c3}");
    }

    #[test]
    fn r4_4_embedded_json_does_not_fail_open_after_many_valid_or_non_json_brackets() {
        let trailing = r#"{"name":"API_KEY","value":"TRAILING_JSON_SECRET"}"#;

        let jsonl = format!("{}{trailing}", "{\"a\":1}\n".repeat(70));
        let out_jsonl = redact_secrets(&jsonl);
        assert!(
            !out_jsonl.contains("TRAILING_JSON_SECRET"),
            "leaked after 70 JSONL lines"
        );
        assert!(out_jsonl.contains("{\"a\":1}"));

        let refs = format!("{}{trailing}", "see footnote [1]\n".repeat(70));
        let out_refs = redact_secrets(&refs);
        assert!(
            !out_refs.contains("TRAILING_JSON_SECRET"),
            "leaked after 70 [1] refs"
        );

        let idx_lines = format!("{}{trailing}", "let x = a[0];\n".repeat(70));
        let out_idx = redact_secrets(&idx_lines);
        assert!(
            !out_idx.contains("TRAILING_JSON_SECRET"),
            "leaked after 70 a[0] lines"
        );

        let log_lines = format!(
            "{}{trailing}",
            "[2027-01-02T00:00:00Z] INFO ok\n".repeat(70)
        );
        let out_logs = redact_secrets(&log_lines);
        assert!(
            !out_logs.contains("TRAILING_JSON_SECRET"),
            "leaked after 70 timestamp log lines"
        );

        // Even when the failed-parse budget is intentionally exhausted by 300 malformed JSON
        // fragments, redaction must fail closed instead of leaking the trailing JSON secret.
        let hostile_budget = format!("{}{trailing}", "{\"broken\": ".repeat(300));
        let out_hostile = redact_secrets(&hostile_budget);
        assert!(
            !out_hostile.contains("TRAILING_JSON_SECRET"),
            "failed open after exhausting failed-parse budget"
        );
        assert!(out_hostile.contains("[REDACTED]"));
    }

    #[test]
    fn r4_5_no_secret_kept_in_prefix_for_base64_and_plain_lines_while_typed_decls_work() {
        let b64 = redact_secrets("password: dG9wLXNlY3JldA==");
        assert!(
            !b64.contains("dG9wLXNlY3JldA"),
            "R4-5 leaked base64 secret in prefix: {b64}"
        );
        assert_eq!(b64, "password: [REDACTED]");

        let login = redact_secrets("login password: LOGIN_PASS_SECRET host=db1");
        assert!(
            !login.contains("LOGIN_PASS_SECRET"),
            "R4-5 leaked login password in prefix: {login}"
        );
        assert_eq!(login, "login password: [REDACTED]");

        let typed = concat!(
            "const password: string = \"TS_TYPED_R4_SECRET\"\n",
            "var password string = \"GO_TYPED_R4_SECRET\"\n",
            "const API_KEY: &'static str = \"RUST_TYPED_R4_SECRET\";\n",
        );
        let out_typed = redact_secrets(typed);
        for secret in [
            "TS_TYPED_R4_SECRET",
            "GO_TYPED_R4_SECRET",
            "RUST_TYPED_R4_SECRET",
        ] {
            assert!(
                !out_typed.contains(secret),
                "leaked typed decl secret '{secret}': {out_typed}"
            );
        }
        assert!(out_typed.contains("const password: string = [REDACTED]"));
        assert!(out_typed.contains("var password = [REDACTED]"));
        assert!(out_typed.contains("const API_KEY: &'static str = [REDACTED];"));
    }

    #[test]
    fn should_fix_diff_grep_arrow_prefixes_and_escaped_json_log_line() {
        let prefixed = concat!(
            "+password: |\n+  DIFF_YAML_SECRET\n host: diff_ctx.example.com\n",
            "-password: |\n-  DIFF_DEL_YAML_SECRET\n-host: del.example.com\n",
            "- password: |\n  LIST_YAML_SECRET\nhost: list_sibling.example.com\n",
            "12:password: |\n13:  GREP_YAML_SECRET\n14:host: grep.example.com\n",
            "1→password: |\n2→  ARROW_YAML_SECRET\n3→host: arrow.example.com\n",
            "+- name: API_KEY\n+  value: DIFF_K8S_SECRET\n",
            "12:- name: API_KEY\n13:  value: GREP_K8S_SECRET\n",
            "1→- name: API_KEY\n2→  value: ARROW_K8S_SECRET\n",
        );
        let out_prefixed = redact_secrets(prefixed);
        for secret in [
            "DIFF_YAML_SECRET",
            "DIFF_DEL_YAML_SECRET",
            "LIST_YAML_SECRET",
            "GREP_YAML_SECRET",
            "ARROW_YAML_SECRET",
            "DIFF_K8S_SECRET",
            "GREP_K8S_SECRET",
            "ARROW_K8S_SECRET",
        ] {
            assert!(
                !out_prefixed.contains(secret),
                "leaked prefixed secret '{secret}':\n{out_prefixed}"
            );
        }
        assert!(out_prefixed.contains("host: diff_ctx.example.com"));
        assert!(out_prefixed.contains("host: del.example.com"));
        assert!(out_prefixed.contains("host: list_sibling.example.com"));
        assert!(out_prefixed.contains("host: grep.example.com"));
        assert!(out_prefixed.contains("host: arrow.example.com"));

        let escaped_log = r#"log: {\"credentials\":{\"value\":\"ESCAPED_JSON_LOG_SECRET\"}}"#;
        let out_esc = redact_secrets(escaped_log);
        assert!(
            !out_esc.contains("ESCAPED_JSON_LOG_SECRET"),
            "leaked escaped JSON log secret: {out_esc}"
        );
        assert!(out_esc.contains("[REDACTED]"));
    }

    #[test]
    fn r5_1_redacts_tail_after_earlier_pass_and_base64url_headers() {
        let b64_43 = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVowMTIzNDU";
        let cases = [
            ("password=npm_abcdefgh!XSEC_NPM", "XSEC_NPM"),
            ("API_TOKENS=glpat-aaaaaaaaaa,XSEC_GLPAT", "XSEC_GLPAT"),
            ("secret=Bearer abc:XSEC_BEARER", "XSEC_BEARER"),
            (&format!("api_key: {b64_43}-XSEC_B64URL"), "XSEC_B64URL"),
            ("api_keys: glpat-aaaaaaaaaa, XSEC_LIST", "XSEC_LIST"),
        ];
        for (input, secret) in cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "R5-1 leaked '{secret}' from '{input}', got: {out}"
            );
            assert!(
                out.contains("[REDACTED]"),
                "expected [REDACTED] for '{input}', got: {out}"
            );
        }

        // Base64url header with `-` and `_` (not just standard base64) is redacted in full.
        let b64url_hdr = "X-Custom-Token: abcdEFGH0123456789-_abcdEFGH0123456789-_XSEC_HDR";
        let out_hdr = redact_secrets(b64url_hdr);
        assert!(
            !out_hdr.contains("XSEC_HDR"),
            "R5-1 leaked base64url header tail: {out_hdr}"
        );
        assert_eq!(out_hdr, "X-Custom-Token: [REDACTED]");

        // Ensure trailing unrelated key on `=` assignment is preserved when separated by whitespace.
        let preserved = redact_secrets("password=npm_abcdefgh host=db1");
        assert_eq!(preserved, "password=[REDACTED] host=db1");
    }

    #[test]
    fn r5_2_declaration_keywords_do_not_keep_secret_in_prefix_while_known_types_work() {
        let plain_cases = [
            ("final password: XSEC_FINAL host=db1", "XSEC_FINAL"),
            ("static token: XSEC_STATIC host=db1", "XSEC_STATIC"),
            ("let secret: XSEC_LET host=db1", "XSEC_LET"),
            ("var api_key: XSEC_VAR host=db1", "XSEC_VAR"),
            ("val password: XSEC_VAL host=db1", "XSEC_VAL"),
        ];
        for (input, secret) in plain_cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "R5-2 leaked '{secret}' from '{input}', got: {out}"
            );
            assert!(
                out.contains("[REDACTED]"),
                "expected [REDACTED] for '{input}', got: {out}"
            );
        }

        let typed_cases = [
            (
                "const password: string = \"XSEC_TS_DECL\"",
                "XSEC_TS_DECL",
                "const password: string = [REDACTED]",
            ),
            (
                "const API_KEY: &'static str = \"XSEC_RUST_DECL\";",
                "XSEC_RUST_DECL",
                "const API_KEY: &'static str = [REDACTED];",
            ),
            (
                "let secret: Option<String> = \"XSEC_OPT_DECL\";",
                "XSEC_OPT_DECL",
                "let secret: Option<String> = [REDACTED];",
            ),
            (
                "var password string = \"XSEC_GO_DECL\"",
                "XSEC_GO_DECL",
                "var password = [REDACTED]",
            ),
        ];
        for (input, secret, expected) in typed_cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "R5-2 typed decl leaked '{secret}': {out}"
            );
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn r5_3_pure_json_redacts_camelcase_session_token_and_db_pass_without_redacting_counts() {
        let json_cases = [
            (r#"{"accessToken":"XSEC_ACC"}"#, "XSEC_ACC"),
            (r#"{"refreshToken":"XSEC_REF"}"#, "XSEC_REF"),
            (r#"{"authToken":"XSEC_AUTH"}"#, "XSEC_AUTH"),
            (r#"{"sessionToken":"XSEC_SESS"}"#, "XSEC_SESS"),
            (r#"{"apiToken":"XSEC_API"}"#, "XSEC_API"),
            (r#"{"privateKey":"XSEC_PRIV"}"#, "XSEC_PRIV"),
            (
                r#"{"Result":{"SessionToken":"XSEC_NESTED"}}"#,
                "XSEC_NESTED",
            ),
            (r#"{"DB_PASS":"XSEC_DBPASS"}"#, "XSEC_DBPASS"),
            (
                r#"{"name":"DB_PASS","value":"XSEC_ENV_DBPASS"}"#,
                "XSEC_ENV_DBPASS",
            ),
        ];
        for (input, secret) in json_cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "R5-3 leaked '{secret}' from '{input}', got: {out}"
            );
            assert!(
                out.contains("[REDACTED]"),
                "expected [REDACTED] for '{input}', got: {out}"
            );
        }

        // Numeric token counts, session_id, and boolean/non-secret `passed` must NOT be redacted.
        let safe_json = r#"{"tokens":1200,"prompt_tokens":500,"promptTokens":500,"budget_tokens":2000,"session_id":"s1","passed":true,"bypass":false}"#;
        let out_safe = redact_secrets(safe_json);
        let parsed: Value = serde_json::from_str(&out_safe).expect("valid safe json");
        assert_eq!(parsed["tokens"], 1200);
        assert_eq!(parsed["prompt_tokens"], 500);
        assert_eq!(parsed["promptTokens"], 500);
        assert_eq!(parsed["budget_tokens"], 2000);
        assert_eq!(parsed["session_id"], "s1");
        assert_eq!(parsed["passed"], true);
        assert_eq!(parsed["bypass"], false);
    }

    #[test]
    fn r5_should_fix_yaml_lists_db_pass_tags_anchors_mixed_prefixes_and_arg_arrays() {
        let yaml_list = "api_keys:\n- k1_list_sec\n- XSEC_YAML_LIST\nhost: keep.example.com\n";
        let out_list = redact_secrets(yaml_list);
        assert!(!out_list.contains("k1_list_sec"), "leaked k1: {out_list}");
        assert!(
            !out_list.contains("XSEC_YAML_LIST"),
            "leaked XSEC_YAML_LIST: {out_list}"
        );
        assert!(
            out_list.contains("host: keep.example.com"),
            "ate sibling host: {out_list}"
        );

        let db_pass = "db_pass:\n  XSEC_DB_PASS_NL\nhost: keep2.example.com\n";
        let out_db_pass = redact_secrets(db_pass);
        assert!(
            !out_db_pass.contains("XSEC_DB_PASS_NL"),
            "leaked db_pass next line: {out_db_pass}"
        );
        assert!(out_db_pass.contains("host: keep2.example.com"));

        let escaped_db_pass = r"log: db_pass:\n  XSEC_ESC_DB_PASS";
        let out_esc_db = redact_secrets(escaped_db_pass);
        assert!(
            !out_esc_db.contains("XSEC_ESC_DB_PASS"),
            "leaked escaped db_pass: {out_esc_db}"
        );

        let yaml_tag = "password: !!binary |\n  XSEC_YAML_TAG\nhost: keep3.example.com\n";
        let out_tag = redact_secrets(yaml_tag);
        assert!(
            !out_tag.contains("XSEC_YAML_TAG"),
            "leaked !!binary secret: {out_tag}"
        );
        assert!(out_tag.contains("host: keep3.example.com"));

        let yaml_anchor = "password: &a |\n  XSEC_YAML_ANCHOR\nhost: keep4.example.com\n";
        let out_anchor = redact_secrets(yaml_anchor);
        assert!(
            !out_anchor.contains("XSEC_YAML_ANCHOR"),
            "leaked &a anchor secret: {out_anchor}"
        );
        assert!(out_anchor.contains("host: keep4.example.com"));

        let grep_na = "12:password: |\n13-  XSEC_GREP_NA\n14-host: keep5.example.com\n";
        let out_grep = redact_secrets(grep_na);
        assert!(
            !out_grep.contains("XSEC_GREP_NA"),
            "leaked grep -nA secret: {out_grep}"
        );
        assert!(out_grep.contains("host: keep5.example.com"));

        let file_grep = "config.yaml:12:password: |\nconfig.yaml-13-  XSEC_FILE_GREP\nconfig.yaml-14-host: keep6.example.com\n";
        let out_file_grep = redact_secrets(file_grep);
        assert!(
            !out_file_grep.contains("XSEC_FILE_GREP"),
            "leaked file:line grep secret: {out_file_grep}"
        );
        assert!(out_file_grep.contains("host: keep6.example.com"));

        let diff_ctx =
            " password: |\n-  XSEC_DIFF_OLD\n+  XSEC_DIFF_NEW\n host: keep7.example.com\n";
        let out_diff_ctx = redact_secrets(diff_ctx);
        assert!(
            !out_diff_ctx.contains("XSEC_DIFF_OLD"),
            "leaked diff ctx old secret: {out_diff_ctx}"
        );
        assert!(
            !out_diff_ctx.contains("XSEC_DIFF_NEW"),
            "leaked diff ctx new secret: {out_diff_ctx}"
        );
        assert!(out_diff_ctx.contains("host: keep7.example.com"));

        let arg_arr = r#"["app","--password","XSEC_ARG_ARR","--token","XSEC_ARG_TOK","-p","XSEC_ARG_P","-u","XSEC_ARG_U","--port","5432"]"#;
        let out_arr = redact_secrets(arg_arr);
        for leaked in ["XSEC_ARG_ARR", "XSEC_ARG_TOK", "XSEC_ARG_P", "XSEC_ARG_U"] {
            assert!(
                !out_arr.contains(leaked),
                "leaked arg array secret '{leaked}': {out_arr}"
            );
        }
        assert!(
            out_arr.contains("\"5432\""),
            "should preserve non-secret flag arg: {out_arr}"
        );
    }

    #[test]
    fn r6_1_redacts_arbitrary_go_declaration_types_and_spaced_typed_values() {
        let cases = [
            ("var password MyType = \"XSEC_MYTYPE\"", "XSEC_MYTYPE"),
            (
                "var password sql.NullString = \"XSEC_SQLNULL\"",
                "XSEC_SQLNULL",
            ),
            ("var token *string = \"XSEC_PTRSTR\"", "XSEC_PTRSTR"),
            (
                "var apiKey *string = aws.String(\"XSEC_AWSSTR\")",
                "XSEC_AWSSTR",
            ),
            (
                "var token types.String = \"XSEC_TYPESSTR\"",
                "XSEC_TYPESSTR",
            ),
            (
                "var apiKeys []string = []string{\"a\",\"XSEC_SLICE\"}",
                "XSEC_SLICE",
            ),
            (
                "var tokens map[string]string = map[string]string{\"a\": \"XSEC_MAP\"}",
                "XSEC_MAP",
            ),
            ("var password [4]byte = \"XSEC_ARR4\"", "XSEC_ARR4"),
            (
                "var jwtSecret []byte = []byte(\"my XSEC_BYTES phrase\")",
                "XSEC_BYTES",
            ),
            (
                "let password: Option<&str> = Some(\"correct horse XSEC_OPT_SPACE\");",
                "XSEC_OPT_SPACE",
            ),
            (
                "const apiKeys: any = ['k1', 'XSEC_ANY_ARR']",
                "XSEC_ANY_ARR",
            ),
        ];
        for (input, secret) in cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "R6-1 leaked '{secret}' from '{input}', got: {out}"
            );
            assert!(
                out.contains("[REDACTED]"),
                "expected [REDACTED] for '{input}', got: {out}"
            );
        }

        // Verify R5-2 is NOT re-introduced.
        let r5_2_cases = [
            ("final password: XSEC_R52_FINAL host=db1", "XSEC_R52_FINAL"),
            ("static token: XSEC_R52_STATIC host=db1", "XSEC_R52_STATIC"),
        ];
        for (input, secret) in r5_2_cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "R5-2 regression leaked '{secret}' from '{input}', got: {out}"
            );
            assert!(out.contains("[REDACTED]"));
        }
    }

    #[test]
    fn r6_should_fix_json_keys_non_numeric_tokens_mixed_prefixes_and_compound_cli_flags() {
        // Should-fix #2 & #3: JSON sensitive keys and non-numeric `tokens`.
        let json_cases = [
            (r#"{"ssh_passphrase":"XSEC_PASSPHRASE"}"#, "XSEC_PASSPHRASE"),
            (r#"{"TOKEN_PROD":"XSEC_TOK_PROD"}"#, "XSEC_TOK_PROD"),
            (r#"{"GITHUB_TOKEN_2":"XSEC_GH_TOK2"}"#, "XSEC_GH_TOK2"),
            (r#"{"token_value":"XSEC_TOK_VAL"}"#, "XSEC_TOK_VAL"),
            (
                r#"{"name":"GITHUB_TOKEN_PROD","value":"XSEC_ENV_GH_PROD"}"#,
                "XSEC_ENV_GH_PROD",
            ),
            (r#"{"db_pass_1":"XSEC_DB_PASS_1"}"#, "XSEC_DB_PASS_1"),
            (r#"{"openaiKey":"XSEC_OPENAI_KEY"}"#, "XSEC_OPENAI_KEY"),
            (r#"{"stripeKey":"XSEC_STRIPE_KEY"}"#, "XSEC_STRIPE_KEY"),
            (r#"{"tokens":["XSEC_TOKENS_ARR"]}"#, "XSEC_TOKENS_ARR"),
            (r#"{"tokens":"XSEC_TOKENS_STR"}"#, "XSEC_TOKENS_STR"),
        ];
        for (input, secret) in json_cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "R6 JSON leaked '{secret}' from '{input}', got: {out}"
            );
            assert!(
                out.contains("[REDACTED]"),
                "expected [REDACTED] for '{input}', got: {out}"
            );
        }

        // Non-secret keys and numeric `tokens` counts must be preserved.
        let safe_json = r#"{"tokens":1200,"session_id":"s1","public_key":"pk1","key_id":"kid1","passed":true,"bypass":false,"passrate":0.95,"passport":"p1","compass":"north","token_count":50,"token_limit":4096,"token_type":"bearer","max_tokens":1000,"prompt_tokens":200,"completion_tokens":300}"#;
        let out_safe = redact_secrets(safe_json);
        let parsed: Value = serde_json::from_str(&out_safe).expect("valid safe json");
        assert_eq!(parsed["tokens"], 1200);
        assert_eq!(parsed["session_id"], "s1");
        assert_eq!(parsed["public_key"], "pk1");
        assert_eq!(parsed["key_id"], "kid1");
        assert_eq!(parsed["passed"], true);
        assert_eq!(parsed["bypass"], false);
        assert_eq!(parsed["passrate"], 0.95);
        assert_eq!(parsed["passport"], "p1");
        assert_eq!(parsed["compass"], "north");
        assert_eq!(parsed["token_count"], 50);
        assert_eq!(parsed["token_limit"], 4096);
        assert_eq!(parsed["token_type"], "bearer");
        assert_eq!(parsed["max_tokens"], 1000);
        assert_eq!(parsed["prompt_tokens"], 200);
        assert_eq!(parsed["completion_tokens"], 300);

        // Should-fix #4: absolute-path grep -n on YAML block scalars & mixed prefixes on K8s name/value pairs.
        let abs_grep = "/etc/app/c.yaml:12:password: |\n/etc/app/c.yaml-13-  XSEC_ABS_GREP\n/etc/app/c.yaml-14-host: keep_abs.example.com\n";
        let out_abs = redact_secrets(abs_grep);
        assert!(
            !out_abs.contains("XSEC_ABS_GREP"),
            "leaked absolute-path grep YAML secret: {out_abs}"
        );
        assert!(out_abs.contains("host: keep_abs.example.com"));

        let mixed_k8s = concat!(
            "12:- name: API_KEY\n13-  value: XSEC_MIXED_K8S_1\n",
            "c.yaml:12:- name: DB_PASSWORD\nc.yaml-13-  value: XSEC_MIXED_K8S_2\n",
            "/etc/app/c.yaml:12:- name: AUTH_TOKEN\n/etc/app/c.yaml-13-  value: XSEC_MIXED_K8S_3\n",
            " - name: API_SECRET\n+  value: XSEC_MIXED_K8S_DIFF\n",
        );
        let out_k8s = redact_secrets(mixed_k8s);
        for leaked in [
            "XSEC_MIXED_K8S_1",
            "XSEC_MIXED_K8S_2",
            "XSEC_MIXED_K8S_3",
            "XSEC_MIXED_K8S_DIFF",
        ] {
            assert!(
                !out_k8s.contains(leaked),
                "leaked mixed-prefix K8s secret '{leaked}':\n{out_k8s}"
            );
        }

        // Should-fix #5: compound CLI flags in text and JSON argv arrays.
        let cli_text = "app --db-password=XSEC_CLI_DBPW --client-secret XSEC_CLI_CSEC --access-token=\"XSEC_CLI_ATOK\" --ssh-passphrase XSEC_CLI_PHRASE --port 5432";
        let out_cli = redact_secrets(cli_text);
        for leaked in [
            "XSEC_CLI_DBPW",
            "XSEC_CLI_CSEC",
            "XSEC_CLI_ATOK",
            "XSEC_CLI_PHRASE",
        ] {
            assert!(
                !out_cli.contains(leaked),
                "leaked compound CLI flag '{leaked}': {out_cli}"
            );
        }
        assert!(out_cli.contains("--port 5432"));

        let cli_arr = r#"["app","--db-password","XSEC_ARR_DBPW","--client-secret","XSEC_ARR_CSEC","--access-token","XSEC_ARR_ATOK","--ssh-passphrase","XSEC_ARR_PHRASE","--port","5432"]"#;
        let out_cli_arr = redact_secrets(cli_arr);
        for leaked in [
            "XSEC_ARR_DBPW",
            "XSEC_ARR_CSEC",
            "XSEC_ARR_ATOK",
            "XSEC_ARR_PHRASE",
        ] {
            assert!(
                !out_cli_arr.contains(leaked),
                "leaked compound CLI argv '{leaked}': {out_cli_arr}"
            );
        }
        assert!(out_cli_arr.contains("\"5432\""));
    }

    #[test]
    fn redacts_cfat_aisg_prefixes_and_underscore_or_key_cli_flags() {
        let prefix_cases = [
            ("CF_TOKEN=cfat_1234567890abcdef", "cfat_1234567890abcdef"),
            (
                "using cfat_AbCdEfGhIjKlMnOp in header",
                "cfat_AbCdEfGhIjKlMnOp",
            ),
            ("token aisg_prefix_secret passed here", "aisg_prefix_secret"),
            (
                r#"{"note":"aisg_12345678_tokenvalue"}"#,
                "aisg_12345678_tokenvalue",
            ),
        ];
        for (input, secret) in prefix_cases {
            let out = redact_secrets(input);
            assert!(
                !out.contains(secret),
                "leaked prefixed token '{secret}' from '{input}', got: {out}"
            );
            assert!(
                out.contains("[REDACTED]"),
                "expected [REDACTED] for '{input}', got: {out}"
            );
        }

        let cli_text = concat!(
            "tool --secret-key=XSEC_SKEY",
            " --private-key XSEC_PKEY",
            " --secret-access-key=\"XSEC_SAKEY\"",
            " --db_password=XSEC_DB_PW",
            " --api_key XSEC_API_KEY",
            " --port 8080",
        );
        let out_cli = redact_secrets(cli_text);
        for leaked in [
            "XSEC_SKEY",
            "XSEC_PKEY",
            "XSEC_SAKEY",
            "XSEC_DB_PW",
            "XSEC_API_KEY",
        ] {
            assert!(
                !out_cli.contains(leaked),
                "leaked CLI flag value '{leaked}': {out_cli}"
            );
        }
        assert!(out_cli.contains("--port 8080"));

        let cli_arr = r#"["tool","--secret-key","XSEC_ARR_SKEY","--private-key","XSEC_ARR_PKEY","--secret-access-key","XSEC_ARR_SAKEY","--db_password","XSEC_ARR_DB_PW","--api_key","XSEC_ARR_API_KEY","--port","8080"]"#;
        let out_arr = redact_secrets(cli_arr);
        for leaked in [
            "XSEC_ARR_SKEY",
            "XSEC_ARR_PKEY",
            "XSEC_ARR_SAKEY",
            "XSEC_ARR_DB_PW",
            "XSEC_ARR_API_KEY",
        ] {
            assert!(
                !out_arr.contains(leaked),
                "leaked CLI argv value '{leaked}': {out_arr}"
            );
        }
        assert!(out_arr.contains("\"8080\""));
    }

    #[test]
    fn dense_json_over_redact_stream_budget_fails_closed() {
        // Dense adversarial payload exceeding `MAX_REDACT_JSON_CONTAINERS` (32,768 containers,
        // ~238 KiB raw) must still abort mid-stream and fail closed to `[REDACTED]` with O(1) AST.
        let dense = format!(
            "{{\"a\":[{{\"\":0}}{}],\"secret\":\"XSEC_SHOULD_NEVER_LEAK\"}}",
            ",{\"\":0}".repeat(MAX_REDACT_JSON_CONTAINERS + 500)
        );
        let redacted_standalone = redact_secrets(&dense);
        assert_eq!(redacted_standalone, "[REDACTED]");

        let embedded = format!("prefix {dense} suffix");
        let redacted_embedded = redact_secrets(&embedded);
        assert!(!redacted_embedded.contains("XSEC_SHOULD_NEVER_LEAK"));
        assert!(redacted_embedded.contains("[REDACTED]"));
        assert!(redacted_embedded.starts_with("prefix "));
        assert!(redacted_embedded.ends_with(" suffix"));
    }

    #[test]
    fn n3_normal_153kib_json_tool_result_with_3000_rows_preserves_data_and_redacts_secrets() {
        // Realistic ~153 KiB JSON tool result containing 3,000 small row objects plus embedded
        // secrets. Streaming JSON redaction must keep all non-secret rows intact instead of
        // collapsing the entire payload to `[REDACTED]`, while redacting every secret value.
        let mut json_buf = String::with_capacity(170 * 1024);
        json_buf.push_str(r#"{"rows":["#);
        for i in 0..3_000 {
            if i > 0 {
                json_buf.push(',');
            }
            if i == 1_500 {
                json_buf.push_str(
                    r#"{"id":1500,"host":"db-primary.internal","password":"XSEC_ROW1500_PASSWORD","note":"Bearer XSEC_ROW1500_BEARER"}"#,
                );
            } else if i == 2_999 {
                json_buf.push_str(
                    r#"{"id":2999,"name":"API_TOKEN","value":"XSEC_ROW2999_ENV_SECRET","status":"ok"}"#,
                );
            } else {
                json_buf.push_str(&format!(
                    r#"{{"id":{i},"svc":"worker-{i:04}","ok":true,"ms":42}}"#
                ));
            }
        }
        json_buf.push_str(r#"],"summary":"3000 rows fetched"}"#);
        assert!(
            json_buf.len() >= 145 * 1024 && json_buf.len() <= 170 * 1024,
            "fixture size {} should be ~153 KiB",
            json_buf.len()
        );

        let redacted = redact_secrets(&json_buf);
        assert_ne!(
            redacted, "[REDACTED]",
            "normal 153 KiB JSON tool result must not fail closed to a single [REDACTED]"
        );
        assert!(!redacted.contains("XSEC_ROW1500_PASSWORD"));
        assert!(!redacted.contains("XSEC_ROW1500_BEARER"));
        assert!(!redacted.contains("XSEC_ROW2999_ENV_SECRET"));
        assert!(redacted.contains(r#""svc":"worker-0000""#));
        assert!(redacted.contains(r#""summary":"3000 rows fetched""#));

        let parsed: Value =
            serde_json::from_str(&redacted).expect("redacted 153 KiB JSON must stay valid JSON");
        assert_eq!(parsed["rows"].as_array().map(Vec::len), Some(3_000));
        assert_eq!(parsed["rows"][0]["svc"], "worker-0000");
        assert_eq!(parsed["rows"][1_500]["host"], "db-primary.internal");
        assert_eq!(parsed["rows"][1_500]["password"], "[REDACTED]");
        assert_eq!(parsed["rows"][1_500]["note"], "Bearer [REDACTED]");
        assert_eq!(parsed["rows"][2_999]["value"], "[REDACTED]");
        assert_eq!(parsed["rows"][2_999]["status"], "ok");
    }

    #[test]
    fn r4_b1_redacts_orphan_pem_private_key_end_block() {
        let orphan = concat!(
            "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7secretBodyLine1\n",
            "xYz9876543210secretBodyLine2==\n",
            "-----END RSA PRIVATE KEY-----\n",
            "after pem footer"
        );
        let out = redact_secrets(orphan);
        assert!(
            !out.contains("secretBodyLine1"),
            "leaked PEM body line 1: {out}"
        );
        assert!(
            !out.contains("secretBodyLine2"),
            "leaked PEM body line 2: {out}"
        );
        assert!(
            !out.contains("-----END RSA PRIVATE KEY-----"),
            "left orphan PEM footer: {out}"
        );
        assert!(out.contains("[REDACTED PEM]"));
        assert!(out.contains("after pem footer"));

        let after_trunc = concat!(
            "safe head line\n[truncated]\n",
            "MIIEpAIBAAKCAQEAorphanKeyBodyLine999\n",
            "-----END PRIVATE KEY-----\n",
            "kept trailing note"
        );
        let out_trunc = redact_secrets(after_trunc);
        assert!(
            out_trunc.contains("safe head line"),
            "must preserve head before [truncated]"
        );
        assert!(
            !out_trunc.contains("orphanKeyBodyLine999"),
            "leaked PEM body after [truncated]: {out_trunc}"
        );
        assert!(out_trunc.contains("[REDACTED PEM]"));
        assert!(out_trunc.contains("kept trailing note"));
    }

    #[test]
    fn r5_b1_streaming_json_redacts_key_value_env_entries_matching_value_redactor() {
        let cases = [
            // Exact reproducer from R5-B1
            (
                r#"{"envs":[{"key":"DB_PASSWORD","type":"plain","value":"hunter2plainvalue"}]}"#,
                vec!["DB_PASSWORD", "hunter2plainvalue"],
            ),
            // Forward key order across string, number, object, array, bool, null
            (
                r#"{"key":"DB_PASSWORD","value":"str_secret_val"}"#,
                vec!["DB_PASSWORD", "str_secret_val"],
            ),
            (
                r#"{"key":"DB_PASSWORD","value":987654321}"#,
                vec!["DB_PASSWORD", "987654321"],
            ),
            (
                r#"{"key":"DB_PASSWORD","value":{"nested":"obj_secret_val","n":1}}"#,
                vec!["DB_PASSWORD", "obj_secret_val"],
            ),
            (
                r#"{"key":"DB_PASSWORD","value":["arr_secret_1","arr_secret_2"]}"#,
                vec!["DB_PASSWORD", "arr_secret_1", "arr_secret_2"],
            ),
            (r#"{"key":"DB_PASSWORD","value":null}"#, vec!["DB_PASSWORD"]),
            // Reverse key order ("value" before "key") across string, number, object, array, null
            (
                r#"{"value":"rev_str_secret_val","key":"DB_PASSWORD"}"#,
                vec!["DB_PASSWORD", "rev_str_secret_val"],
            ),
            (
                r#"{"value":123456789,"key":"DB_PASSWORD"}"#,
                vec!["DB_PASSWORD", "123456789"],
            ),
            (
                r#"{"value":{"nested":"rev_obj_secret_val","ok":true},"key":"DB_PASSWORD"}"#,
                vec!["DB_PASSWORD", "rev_obj_secret_val"],
            ),
            (
                r#"{"value":["rev_arr_1","rev_arr_2"],"key":"DB_PASSWORD"}"#,
                vec!["DB_PASSWORD", "rev_arr_1", "rev_arr_2"],
            ),
            (r#"{"value":null,"key":"DB_PASSWORD"}"#, vec!["DB_PASSWORD"]),
            // Case-insensitive KEY/VALUE
            (
                r#"{"VALUE":"ci_secret_val","KEY":"API_TOKEN"}"#,
                vec!["API_TOKEN", "ci_secret_val"],
            ),
            // Non-sensitive env key: "key" is still always-sensitive, "value" stays intact
            (r#"{"key":"APP_ENV","value":"production"}"#, vec!["APP_ENV"]),
            (r#"{"value":"production","key":"APP_ENV"}"#, vec!["APP_ENV"]),
        ];

        for (raw_json, forbidden) in cases {
            let parsed_in: Value = serde_json::from_str(raw_json).expect("valid fixture json");
            let expected = redact_json_value(&parsed_in);

            // 1. Standalone JSON via streaming `redact_secrets`
            let standalone = redact_secrets(raw_json);
            for secret in &forbidden {
                assert!(
                    !standalone.contains(secret),
                    "R5-B1 standalone leaked '{secret}' in {raw_json} -> {standalone}"
                );
            }
            let standalone_val: Value =
                serde_json::from_str(&standalone).expect("redacted standalone json must parse");
            assert_eq!(
                standalone_val, expected,
                "R5-B1 standalone mismatch vs redact_json_value for {raw_json}"
            );

            // 2. Embedded JSON inside surrounding prose (verify exact parity of the streaming
            // embedded-JSON pass AND end-to-end `redact_secrets` with regex pass).
            let embedded_in = format!("prefix log {raw_json} trailing log");
            let embedded_streamed = redact_embedded_json(&embedded_in, 0);
            let embedded_json = embedded_streamed
                .strip_prefix("prefix log ")
                .and_then(|s| s.strip_suffix(" trailing log"))
                .expect("prefix/suffix preserved");
            let embedded_val: Value =
                serde_json::from_str(embedded_json).expect("redacted embedded json must parse");
            assert_eq!(
                embedded_val, expected,
                "R5-B1 embedded mismatch vs redact_json_value for {raw_json}"
            );

            let embedded = redact_secrets(&embedded_in);
            for secret in &forbidden {
                assert!(
                    !embedded.contains(secret),
                    "R5-B1 embedded leaked '{secret}' in {embedded_in} -> {embedded}"
                );
            }
            assert!(embedded.starts_with("prefix log "));
            assert!(embedded.ends_with(" trailing log"));
            if raw_json.contains(r#""APP_ENV""#) {
                assert!(
                    embedded.contains(r#""value":"production""#),
                    "non-sensitive APP_ENV value should stay intact in embedded output: {embedded}"
                );
            } else if raw_json.contains(r#""value":null"#) {
                assert!(
                    embedded.contains(r#""value":null"#),
                    "null value should stay null in embedded output: {embedded}"
                );
            } else if raw_json.contains(r#""VALUE":"#) {
                assert!(
                    embedded.contains(r#""VALUE":"[REDACTED]""#),
                    "case-insensitive VALUE must be redacted in embedded output: {embedded}"
                );
            } else {
                assert!(
                    embedded.contains(r#""value":"[REDACTED]""#),
                    "sensitive env value must be redacted in embedded output: {embedded}"
                );
            }
        }
    }

    #[test]
    fn r5_b2_malformed_nested_brackets_under_300_bytes_completes_without_backtracking() {
        let mut s = "x".to_owned();
        for _ in 0..4 {
            let escaped = serde_json::to_string(&s).expect("json escape");
            s = format!("{}{} x]", "[".repeat(60), escaped);
        }
        assert_eq!(
            s.len(),
            283,
            "reproducer should be the exact 283-byte a=60, depth=4 payload"
        );

        // Warm one-time LazyLock regex initialization before timing the parser path.
        let _ = redact_secrets("warmup");

        let started = std::time::Instant::now();
        let out = redact_secrets(&s);
        let elapsed = started.elapsed();
        assert_eq!(out, s);
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "R5-B2 standalone malformed nested brackets took {elapsed:?} (limit 500ms)"
        );

        // Also check when embedded in prose and wrapped inside valid outer JSON.
        let embedded = format!("log prefix {s} log suffix");
        let started_emb = std::time::Instant::now();
        let _ = redact_secrets(&embedded);
        let elapsed_emb = started_emb.elapsed();
        assert!(
            elapsed_emb < std::time::Duration::from_millis(500),
            "R5-B2 embedded malformed nested brackets took {elapsed_emb:?} (limit 500ms)"
        );

        let wrapped = serde_json::to_string(&json!({"msg": s})).expect("wrap json");
        let started_wrap = std::time::Instant::now();
        let _ = redact_secrets(&wrapped);
        let elapsed_wrap = started_wrap.elapsed();
        assert!(
            elapsed_wrap < std::time::Duration::from_millis(500),
            "R5-B2 JSON-wrapped malformed nested brackets took {elapsed_wrap:?} (limit 500ms)"
        );
        println!(
            "[timing] R5-B2 a=60 depth=4 ({} bytes): standalone={elapsed:?}, embedded={elapsed_emb:?}, wrapped={elapsed_wrap:?}",
            s.len()
        );
    }

    #[test]
    fn orphan_pem_preserves_prose_mentions_while_redacting_truncated_pem_blocks() {
        let inline_prose =
            "Please check the parser for -----END PRIVATE KEY----- and then fix issue 42";
        assert_eq!(redact_secrets(inline_prose), inline_prose);

        let multiline_prose = concat!(
            "Please check the parser when it hits:\n",
            "-----END PRIVATE KEY-----\n",
            "and then fix issue 42"
        );
        assert_eq!(redact_secrets(multiline_prose), multiline_prose);

        let prose_after_trunc = concat!(
            "head line\n[truncated]\n",
            "Please check the parser for -----END PRIVATE KEY----- and then fix issue 42"
        );
        assert_eq!(redact_secrets(prose_after_trunc), prose_after_trunc);

        // Prose followed by a real orphan PEM body + footer preserves the prose and redacts the PEM.
        let prose_then_pem = concat!(
            "Here is the truncated key tail:\n",
            "Proc-Type: 4,ENCRYPTED\n",
            "DEK-Info: AES-128-CBC,0123456789ABCDEF0123456789ABCDEF\n",
            "\n",
            "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7secretBodyLine1\n",
            "xYz9876543210secretBodyLine2==\n",
            "-----END RSA PRIVATE KEY-----\n",
            "and then fix issue 42"
        );
        let out = redact_secrets(prose_then_pem);
        assert!(
            out.starts_with("Here is the truncated key tail:\n[REDACTED PEM]"),
            "must preserve leading prose and redact PEM header+body+footer: {out}"
        );
        assert!(!out.contains("0123456789ABCDEF"));
        assert!(!out.contains("secretBodyLine1"));
        assert!(!out.contains("secretBodyLine2"));
        assert!(!out.contains("-----END RSA PRIVATE KEY-----"));
        assert!(out.ends_with("and then fix issue 42"));

        // CRLF and indented orphan PEM blocks are redacted identically.
        let crlf_indented = concat!(
            "  MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7secretCrlf1\r\n",
            "  xYz9876543210secretCrlf2==\r\n",
            "  -----END RSA PRIVATE KEY-----\r\n",
            "tail"
        );
        let out_crlf = redact_secrets(crlf_indented);
        assert!(!out_crlf.contains("secretCrlf1"));
        assert!(!out_crlf.contains("secretCrlf2"));
        assert!(!out_crlf.contains("-----END RSA PRIVATE KEY-----"));
        assert!(out_crlf.contains("[REDACTED PEM]"));
        assert!(out_crlf.ends_with("tail"));
    }

    #[test]
    fn r6_b1_orphan_pem_end_scan_is_linear_on_2mib_multiline_and_1mib_single_line() {
        // Warm one-time LazyLock regex initialization before timing.
        let _ = redact_secrets("warmup");

        let line = "-----END PRIVATE KEY-----\n";
        let multiline_repeats = (2 * 1024 * 1024) / line.len();
        let multiline = line.repeat(multiline_repeats);
        assert!(multiline.len() >= 2 * 1024 * 1024 - line.len());

        let started_orphan_multi = std::time::Instant::now();
        let out_orphan_multi = redact_orphan_pem_end_blocks(&multiline);
        let elapsed_orphan_multi = started_orphan_multi.elapsed();
        assert_eq!(out_orphan_multi.as_ref(), multiline.as_str());
        assert!(
            elapsed_orphan_multi < std::time::Duration::from_millis(500),
            "R6-B1 redact_orphan_pem_end_blocks 2 MiB multiline took {elapsed_orphan_multi:?} (limit 500ms)"
        );

        // Full `redact_secrets` runs ~20 regexes over 2 MiB; in unoptimized debug builds
        // `regex-automata` is ~20x slower than release, so allow headroom in debug while
        // enforcing the strict <500ms budget in release (expected <50ms).
        let full_limit = if cfg!(debug_assertions) {
            std::time::Duration::from_secs(5)
        } else {
            std::time::Duration::from_millis(500)
        };

        let started_multi = std::time::Instant::now();
        let out_multi = redact_secrets(&multiline);
        let elapsed_multi = started_multi.elapsed();
        assert_eq!(out_multi, multiline);
        assert!(
            elapsed_multi < full_limit,
            "R6-B1 2 MiB repeated orphan PEM END lines took {elapsed_multi:?} (limit {full_limit:?})"
        );

        let token = "-----END PRIVATE KEY-----";
        let single_line_repeats = (1024 * 1024) / token.len();
        let single_line = token.repeat(single_line_repeats);
        assert!(single_line.len() >= 1024 * 1024 - token.len());

        let started_orphan_single = std::time::Instant::now();
        let out_orphan_single = redact_orphan_pem_end_blocks(&single_line);
        let elapsed_orphan_single = started_orphan_single.elapsed();
        assert_eq!(out_orphan_single.as_ref(), single_line.as_str());
        assert!(
            elapsed_orphan_single < std::time::Duration::from_millis(500),
            "R6-B1 redact_orphan_pem_end_blocks 1 MiB single-line took {elapsed_orphan_single:?} (limit 500ms)"
        );

        let started_single = std::time::Instant::now();
        let out_single = redact_secrets(&single_line);
        let elapsed_single = started_single.elapsed();
        assert_eq!(out_single, single_line);
        assert!(
            elapsed_single < full_limit,
            "R6-B1 1 MiB single-line repeated orphan PEM END markers took {elapsed_single:?} (limit {full_limit:?})"
        );

        println!(
            "[timing] R6-B1 orphan PEM END scaling: orphan_2MiB={elapsed_orphan_multi:?}, full_2MiB({} bytes)={elapsed_multi:?}, orphan_1MiB_single={elapsed_orphan_single:?}, full_1MiB_single({} bytes)={elapsed_single:?}",
            multiline.len(),
            single_line.len()
        );
    }

    #[test]
    fn deferred_value_spans_redaction_is_linear_for_many_value_keys_before_sensitive_key() {
        let mut json_buf = String::from("{");
        for i in 0..4_000 {
            json_buf.push_str(&format!(r#""value":"secret_val_{i:04}","#));
        }
        json_buf.push_str(r#""key":"DB_PASSWORD"}"#);

        let _ = redact_secrets("warmup");
        let started = std::time::Instant::now();
        let out = redact_secrets(&json_buf);
        let elapsed = started.elapsed();

        assert!(!out.contains("secret_val_0000"));
        assert!(!out.contains("secret_val_3999"));
        assert!(!out.contains("DB_PASSWORD"));
        assert!(out.contains(r#""value":"[REDACTED]""#));
        assert!(out.contains(r#""key":"[REDACTED]""#));
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "deferred_value_spans redaction for 4000 value keys took {elapsed:?} (limit 500ms)"
        );
    }
}
