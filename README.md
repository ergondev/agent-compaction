# agent-compaction

Unified, standalone Rust context-compaction engine for AI coding agents across providers and harnesses.

## Features

- **Layered Hook Contract (`v1`)**: Runs `PreCompact` and `PostCompact` hooks discovered from `$AGENT_COMPACTION_HOOKS` and executable drop-ins in `<config_dir>/hooks.d/{pre-compact,post-compact}/` in lexicographical order.
- **Fail-Open Execution**: Enforces a bounded per-hook timeout (default `2000` ms) and fails open on timeout, non-zero exit, or invalid JSON output.
- **Per-Hook Metadata Isolation**: Stores `metadata` returned by each `PreCompact` hook keyed by hook name and passes only that hook's own `metadata` back in `PostCompact`.
- **Safe Deferral & Overflow Handling**: `decision: "defer"` skips non-overflow compactions and is ignored on hard `overflow`. `PostCompact` fires for every outcome (`applied`, `fallback`, `deferred`, `error`), while `rehydrate_blocks` and `reload_skills` apply only when context changed (`applied` or `fallback`).
- **Unified Active-Skill Model**: Tracks active `SKILL.md` references, protects skill messages, and formats post-compact reload blocks.
- **Modular Core Engine**: Pluggable `WireAdapter`, `CompactionStrategy`, and deterministic `OverflowFallback` traits wired end-to-end with `HookRunner`.

## CLI Overview

```bash
# Compact a JSON message transcript with PreCompact/PostCompact hooks
agent-compaction compact --provider claude --model sonnet --trigger auto --target-tokens 120000 --input transcript.json

# Start the provider wire proxy (skeleton)
agent-compaction proxy --listen 127.0.0.1:8787 --provider generic

# Format active skills into post-compact reload blocks
agent-compaction reload --skill my-skill=/path/to/SKILL.md --budget-tokens 4000

# Inspect or dry-run configured hooks
agent-compaction hooks list
agent-compaction hooks test --event pre-compact
```

## Hook Discovery

Hooks are discovered from two sources and executed in lexicographical order by hook name:

1. `$AGENT_COMPACTION_HOOKS`: Either inline JSON or a path to a JSON file containing a `hooks` array (or a top-level array) of hook definitions (`name`, `event`, `command`, `args`, optional `timeout_ms`).
2. Executable files inside `<config_dir>/hooks.d/pre-compact/` and `<config_dir>/hooks.d/post-compact/`.

`<config_dir>` resolves from `$AGENT_COMPACTION_CONFIG_DIR`, then `$XDG_CONFIG_HOME/agent-compaction`, then `$HOME/.config/agent-compaction`.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
