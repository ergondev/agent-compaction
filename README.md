<p align="center">
  <img src="./banner.png" alt="agent-compaction" width="100%" />
</p>

# agent-compaction

Standalone Rust context-compaction engine, loopback HTTP compaction proxy, post-compact skill reloader, and layered `PreCompact` / `PostCompact` hook runner for AI coding agents.

## Features

- **Multi-Provider Wire Adapters**: Auto-detects and losslessly round-trips Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, Gemini (`contents` / `request.contents`), and JSONL transcripts while preserving atomic tool call/result pairs.
- **Salience Engine & Deterministic Overflow Fallback**: Scores older turns, protects active `SKILL.md` spans and mutating tool calls, preserves error lines when truncating tool outputs, folds short narration, and falls back deterministically under hard overflow.
- **Loopback HTTP/HTTPS Compaction Proxy**: Forwards requests over HTTP or pure-Rust TLS (`rustls` + WebPKI roots + optional `--ca-cert`), maps multiple `--route <prefix>=<upstream>` targets with longest-prefix stripping, writes `--port-file` atomically on bind, rejects WebSocket upgrades with `426 Upgrade Required` for clean HTTP SSE fallback, compacts payloads above a token threshold, splices cached compacted prefixes across consecutive turns, enforces a bounded inline wait ceiling (falling back to in-process deterministic compaction on oversized payloads when the timeout expires), and retries once on upstream context-overflow errors (`400`/`413`/`422`/`500` or early SSE `response.failed`).
- **Post-Compact Skill Reload & `STATE_CONTEXT`**: Persists per-session pinned skills and `STATE_CONTEXT` JSON, tracks accessed `SKILL.md` files automatically from tool-use hook stdin (`reload track-stdin`), reads `SKILL.md` files safely with UTF-8 and size bounds, and formats budget-capped `<reloaded_skill>` blocks as plain text, `PostCompactOutput` JSON, or provider-native hook envelopes (`claude`, `gemini`, `agy`).
- **Native `pre-compact` / `salience` Hook Runner**: Scores recent transcript turns (JSONL, JSON `messages`/`contents`, or inline stdin) with optional HTTP salience scoring and deterministic local fallback, preserves pinned skills and `hooks.d/pre-compact/` drop-in instructions, supports byte-step gating for `agy`, and emits provider-native hook envelopes (`claude`, `codex`, `gemini`, `agy`, `json`).
- **Layered Hook Contract (`v1`)**: Runs `PreCompact` and `PostCompact` hooks in lexicographical order with bounded timeouts, fail-open semantics, and per-hook `metadata` isolation.
- **Structured JSONL Telemetry**: Optional append-only JSONL event sink recording every compaction attempt with configurable schema version.

## Installation and Build

```bash
cargo build --release
```

The compiled binary is at `target/release/agent-compaction`.

## Embedding as a Rust Library

Use `Compactor::builder()` and `CompactionRequest::builder()` to embed compaction, role profiles, keyed live-state superseding, pluggable scorers, and in-process `PreEvict` / `PostCompact` callbacks directly in a Rust host:

```rust
use std::sync::Arc;
use agent_compaction::{
    BuiltinProfile, CompactionRequest, CompactionTrigger, Compactor, GatewayScorerConfig,
    PreEvictInput, PreEvictOutput, ProviderKind,
};
use serde_json::json;

# async fn example() -> Result<(), agent_compaction::CompactionError> {
let compactor = Compactor::builder()
    .with_builtin_profile(BuiltinProfile::Orchestrator)
    .with_gateway_scorer(
        GatewayScorerConfig::new("http://127.0.0.1:8080", "scorer-model")
            .with_api_key("optional-api-key"),
    )
    .with_live_state_superseding(true)
    .with_in_process_pre_evict(Arc::new(|input: &PreEvictInput| {
        let _ = input.evicted_items.len();
        PreEvictOutput::default()
    }))
    .build()?;

let request = CompactionRequest::builder()
    .messages(vec![json!({ "role": "user", "content": "Keep the latest state." })])
    .provider(ProviderKind::Claude)
    .model("claude-sonnet-4")
    .session_id("session-1")
    .trigger(CompactionTrigger::Auto)
    .token_budget(55_000)
    .build();

let result = compactor.compact(request).await?;
assert!(!result.messages.is_empty());
# Ok(())
# }
```

To implement a custom scorer (for example backed by an SDK client), implement `SalienceScorer` and pass it via `.with_scorer(Arc::new(my_scorer))`.

## CLI Usage

### `compact`

Compact a JSON or JSONL conversation payload from a file or stdin:

```bash
agent-compaction compact \
  --input transcript.json \
  --format auto \
  --provider claude \
  --model sonnet \
  --trigger auto \
  --budget-tier medium \
  --target-tokens 60000 \
  --scorer-url https://scorer.example.com/score \
  --scorer-fallback-url http://127.0.0.1:9100/score \
  --scorer-api-key-file /path/to/scorer.token \
  --scorer-timeout-ms 4000 \
  --skill my-skill=/path/to/SKILL.md \
  --stats
```

### `pre-compact` (alias: `salience`)

Score recent transcript turns and emit pre-compaction salience highlights, pinned skills, and `hooks.d/pre-compact/` instructions for native provider hooks (failing open with exit `0` on bad input or missing transcripts):

```bash
# Direct transcript file (plain text or structured JSON)
agent-compaction pre-compact --transcript ./session.jsonl --top 12 --threshold 0.55 --format default
agent-compaction salience --transcript ./session.jsonl --format json

# Claude Code PreCompact hook (reads transcript_path + session_id from stdin)
agent-compaction pre-compact --format claude

# Codex pre-compaction hook
agent-compaction pre-compact --format codex

# Gemini CLI PreCompress hook (emits systemMessage + hookSpecificOutput)
agent-compaction pre-compact --format gemini

# Antigravity (agy) hook with byte-step gating (default 1600000 min / 600000 step)
agent-compaction pre-compact --format agy --min-bytes 1600000 --step-bytes 600000
```

### `proxy`

Start the loopback compaction proxy in front of one or more HTTP/HTTPS upstream endpoints:

```bash
agent-compaction proxy \
  --listen 127.0.0.1:0 \
  --port-file ./proxy.port \
  --route /v1=https://api.example.com \
  --route /google=https://generativelanguage.googleapis.com \
  --upstream https://api.example.com \
  --ca-cert /path/to/custom-ca.pem \
  --scorer-url https://scorer.example.com/score \
  --scorer-fallback-url http://127.0.0.1:9100/score \
  --scorer-api-key-file /path/to/scorer.token \
  --mode proactive \
  --budget-tier frontier \
  --threshold-tokens 400000 \
  --target-tokens 240000 \
  --inline-wait-ms 6000 \
  --log-file ./compaction.jsonl
```

- **Proxy modes**: `--mode <proactive|overflow-only|passthrough>` (or `AGENT_COMPACTION_PROXY_MODE`, default `proactive`) controls when requests are rewritten. `proactive` splices cached prefixes, compacts above threshold (falling back to in-process deterministic compaction — bypassing external hooks and HTTP scorers — if `inline_wait_ms` expires at or above the model context window, or at or above the default 400K threshold when the window is unknown and no larger prompt has succeeded), and retries on overflow. `overflow-only` forwards normal turns untouched (keeping upstream prompt caches hot and letting client-native auto-compaction trigger naturally) and runs deterministic compaction only when upstream reports overflow without populating the prefix cache. `passthrough` forwards HTTP requests and responses untouched with no compaction or overflow retry (WebSocket upgrades are still rejected with `426 Upgrade Required` and `max_compact_bytes` is still enforced).
- **Budget tiers**: `--budget-tier <small|medium|frontier>` (or `AGENT_COMPACTION_BUDGET_TIER`) sets default trigger/target budgets on `compact`, `pre-compact`, and `proxy` (`small`: `100000`/`55000`, `medium`: `200000`/`120000`, `frontier`: `400000`/`240000`). Explicit `--threshold-tokens` and `--target-tokens` override the tier defaults. When a budget tier is active and a model context window is known (`--model-context-window=<model>=<tokens>` or learned from upstream overflow), unset limits are capped at `60%` trigger / `40%` target of that window. Use `--model-context-window=<model>=<tokens>` when `<model>` starts with `-`. When neither `--budget-tier` nor explicit overrides are set, legacy defaults remain unchanged.
- **Multi-route mapping**: Repeatable `--route <prefix>=<upstream_url>` rules match by longest path prefix (exact prefix or followed by `/` or `?`), strip the matched prefix while preserving `/` and query strings, and fall back to `--upstream` if configured (otherwise returning `404 Not Found`). At least one `--route` or `--upstream` is required.
- **Readiness**: `--port-file <path>` writes the bound numeric port atomically once the listener is accepting connections.
- **HTTPS upstreams & custom CAs**: Both `http://` and `https://` upstreams (and scorer endpoints) are supported natively via `rustls` and Mozilla WebPKI roots; pass `--ca-cert <path>` (or `AGENT_COMPACTION_CA_CERT`) to add a custom PEM root CA bundle without weakening default verification.
- **WebSocket `426` & SSE overflow retry**: Requests carrying `Upgrade: websocket` and `Connection: upgrade` receive an immediate `426 Upgrade Required` response so clients fall back cleanly to HTTP SSE. On `200 text/event-stream` responses, early `response.failed` / error events indicating context-length overflow abort the stream and trigger a single deterministic overflow fallback retry transparently.

### `reload`

Manage per-session pinned skills and `STATE_CONTEXT`, or emit post-compact reload blocks:

```bash
# Pin, list, and unpin skills for a session
agent-compaction reload pin --state-dir ./state --session-id s1 my-skill /path/to/SKILL.md
agent-compaction reload list --state-dir ./state --session-id s1
agent-compaction reload unpin --state-dir ./state --session-id s1 my-skill

# Persist STATE_CONTEXT JSON
agent-compaction reload set-state --state-dir ./state --session-id s1 --json '{"task":"phase3"}'
agent-compaction reload get-state --state-dir ./state --session-id s1

# Emit PostCompactOutput JSON (default), raw text, or provider-native hook envelopes
agent-compaction reload --state-dir ./state --session-id s1 --budget-tokens 4000 --format json
agent-compaction reload --state-dir ./state --session-id s1 --budget-tokens 4000 --format text
agent-compaction reload --hook-stdin --only-on-compact --format claude
agent-compaction reload --hook-stdin --only-on-compact --format gemini
agent-compaction reload --hook-stdin --format agy

# Automatically track SKILL.md reads and Skill tool calls from tool-use hook stdin
agent-compaction reload track-stdin --format default   # Claude / Codex / OpenCode
agent-compaction reload track-stdin --format gemini    # Gemini CLI AfterTool
agent-compaction reload track-stdin --format agy       # Antigravity (agy) PostToolUse
agent-compaction reload track-stdin --format json      # JSON summary or {}
```

To use `agent-compaction reload` directly as a drop-in hook in `<config_dir>/hooks.d/post-compact/`, wrap it in an executable script invoking `agent-compaction reload --hook-stdin --format json`.

### `context`

Manage persistent global and per-thread pinned context entries that survive compaction and repeated turns (deduplicated/superseded in-place via `<pinned_context ...>` markers):

```bash
# Pin a global file-backed directive (e.g. GLOBAL.md) locked against agent edits
agent-compaction context pin \
  --key global.rules \
  --scope global \
  --kind directive \
  --file ./GLOBAL.md \
  --priority 100 \
  --actor user \
  --lock \
  --state-dir ./state

# Pin a thread-scoped constraint
agent-compaction context pin \
  --key ui.format \
  --scope thread \
  --thread-id t-1 \
  --kind constraint \
  --mode every-turn \
  --content "Use structured OpenUI tables for status updates." \
  --state-dir ./state

# List, inspect (json, text, or dynamic ui_component payload), and unpin
agent-compaction context list --thread-id t-1 --state-dir ./state --format text
agent-compaction context show --thread-id t-1 --state-dir ./state --format ui
agent-compaction context unpin --key ui.format --scope thread --thread-id t-1 --state-dir ./state

# Execute chat slash commands
agent-compaction context slash --thread-id t-1 --state-dir ./state "/context pin delegate --kind directive -- Delegate workers in parallel"
agent-compaction context slash --thread-id t-1 --state-dir ./state "/context show"
```

### `hooks`

Inspect discovered hooks or dry-run them with a sample `v1` payload:

```bash
agent-compaction hooks list
agent-compaction hooks test --event pre-compact
agent-compaction hooks test --event post-compact --outcome applied
```

### `mcp`

Run `agent-compaction` as a stdio JSON-RPC 2.0 MCP server (newline-delimited JSON on stdin/stdout; diagnostics go exclusively to stderr):

```bash
agent-compaction mcp \
  --default-profile orchestrator \
  --budget-tier medium \
  --hooks-dir ~/.config/agent-compaction \
  --skills-dir ./skills \
  --context-dir ./context \
  --state-dir ./state
```

Exposed MCP tools (see [schemas/mcp-tools.schema.json](schemas/mcp-tools.schema.json)):

| Tool | Purpose |
| --- | --- |
| `compact_messages` | Run compaction via the v2 `Compactor` facade with optional `profile`, `level`, `provider`, `threshold_tokens`, `target_tokens`, `budget_tier`, `supersede_live_state`, `state_key_override`, and `discover_hooks` (default `false`). |
| `supersede_live_state` | Run deterministic keyed live-state superseding (`Compactor::supersede_live_state_only`) without full compaction or hooks. |
| `list_profiles` | List built-in profiles (`inbox`, `orchestrator`, `worker`) and `BudgetTier` defaults (`small`, `medium`, `frontier`). |
| `inspect_hooks` | Read-only discovery of configured `PreCompact`, `PreEvict`, and `PostCompact` hooks with schema paths and version. |
| `rehydrate_skills` | Build deterministic post-compact skill rehydration context blocks from requested skill refs or directories. |
| `pin_context` | Create or update a persistent global or thread pinned context entry (`source_path` confined to `--context-dir`). |
| `unpin_context` | Remove a pinned context entry by `key` and `scope`, enforcing `locked` rules for `actor: "agent"`. |
| `list_pinned_context` | List persisted global and/or thread pinned context entries sorted by priority desc, scope asc, key asc. |
| `show_pinned_context` | Return the `pinned-context/v1` snapshot (see [schemas/pinned-context-v1.schema.json](schemas/pinned-context-v1.schema.json)) including the `ui_component` payload (`pinned_context_panel`). |

Example session over stdio:

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"list_profiles","arguments":{}}}
```

## Supported Wire Formats

| Format | CLI `--format` | Auto-Detection Markers |
| --- | --- | --- |
| Anthropic Messages | `anthropic` | `anthropic_version`, `system` + `max_tokens`, or Anthropic content blocks (`tool_use`, `tool_result`, `thinking`, `image.source`) |
| OpenAI Chat Completions | `openai-chat` | `messages` with `tool_calls`, `tool_call_id`, or `tool`/`developer` roles |
| OpenAI Responses | `openai-responses` | `input` array or Responses item `type` (`function_call`, `function_call_output`, etc.) |
| Gemini | `gemini` | Top-level `contents` or nested `request.contents` with `parts` |
| JSONL Transcript | `transcript` | JSONL lines or messages with `uuid`/`parentUuid` or `toolUses`/`toolResults` |
| Generic | `generic` | Plain JSON message array or object with `messages` |

## `v1` Hook Contract

Hooks are discovered from `$AGENT_COMPACTION_HOOKS` (inline JSON or path to a JSON file) and executable drop-ins in `<config_dir>/hooks.d/pre-compact/` and `<config_dir>/hooks.d/post-compact/`. Hooks execute in lexicographical order with a default timeout of `2000` ms and fail open on timeout, non-zero exit, or invalid JSON.

- **`PreCompact` stdin** (`schema_version: 1`, `event: "pre_compact"`): receives `compaction_id`, `session_id`, `provider`, `model`, `trigger`, `tokens_before`, `target_tokens`, `active_skills`, and `messages`.
- **`PreCompact` stdout** (all fields optional): `decision` (`"allow"` or `"defer"`), `reason`, `protect_indices`, `protect_tool_use_ids`, `pinned_context`, and per-hook `metadata`. `decision: "defer"` skips non-overflow compactions and is ignored on `overflow`.
- **`PostCompact` stdin** (`schema_version: 1`, `event: "post_compact"`): fires for every outcome (`applied`, `fallback`, `deferred`, `error`) and passes back only that hook's own `metadata` object from `PreCompact`.
- **`PostCompact` stdout** (all fields optional): `rehydrate_blocks` and `reload_skills`, applied only when context was modified (`applied` or `fallback`).

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `AGENT_COMPACTION_HOOKS` | Inline JSON or path to a JSON file defining `PreCompact`/`PostCompact` hooks |
| `AGENT_COMPACTION_CONFIG_DIR` | Overrides `<config_dir>` (defaults to `$XDG_CONFIG_HOME/agent-compaction` or `$HOME/.config/agent-compaction`) |
| `AGENT_COMPACTION_STATE_DIR` | Directory for per-session pinned skills and `STATE_CONTEXT` persistence |
| `AGENT_COMPACTION_PROXY_MODE` | Default proxy operating mode (`proactive`, `overflow-only`, or `passthrough`) |
| `AGENT_COMPACTION_BUDGET_TIER` | Default context budget tier for `compact`, `pre-compact`, and `proxy` (`small`, `medium`, or `frontier`) |
| `AGENT_COMPACTION_LOG` | Path to append-only structured JSONL telemetry log file |
| `AGENT_COMPACTION_LOG_SCHEMA` | Schema identifier written to each JSONL event (default `agent-compaction/v1`, e.g. `t3.compaction/v1`) |
| `AGENT_COMPACTION_CA_CERT` | Optional PEM root CA bundle added to TLS verification for HTTPS upstreams and scorers |
| `AGENT_COMPACTION_SCORER_URL` | Optional primary HTTP/HTTPS salience scorer endpoint URL (supports generic JSON and SubQ `/systemone` endpoints; best-effort secret redaction is applied to `goal`, `candidates[].preview`, and `candidates[].role` before every outbound POST) |
| `AGENT_COMPACTION_SCORER_FALLBACK_URL` | Optional secondary HTTP/HTTPS salience scorer endpoint URL used on primary failure |
| `AGENT_COMPACTION_SCORER_MODEL` | Optional model name sent to SubQ `/systemone` salience scorer endpoints (default `subq-snap-latest`) |
| `AGENT_COMPACTION_SCORER_TIMEOUT_MS` | Timeout in milliseconds for HTTP salience scorer calls (default `4000`) |
| `AGENT_COMPACTION_SCORER_API_KEY_FILE` | Optional file containing a bearer API key sent as `Authorization: Bearer <token>` to `--scorer-url`, and to `--scorer-fallback-url` only when both share the same origin (scheme, host, and port). Overridden by `--scorer-api-key-file` |
| `AGENT_COMPACTION_SCORER_API_KEY` | Optional inline bearer API key fallback for `--scorer-url` (and same-origin `--scorer-fallback-url`) when neither `--scorer-api-key-file` nor `AGENT_COMPACTION_SCORER_API_KEY_FILE` is set |
| `AGENT_COMPACTION_AGY_MIN_BYTES` | Minimum transcript byte size before `pre-compact --format agy` fires (default `1600000`) |
| `AGENT_COMPACTION_AGY_STEP_BYTES` | Byte growth step between subsequent `pre-compact --format agy` runs (default `600000`) |

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
