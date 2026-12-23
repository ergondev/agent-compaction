use std::fs;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};
use tempfile::TempDir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_agent-compaction")
}

fn run_bin_with_stdin(args: &[&str], stdin_data: &str) -> Output {
    let mut child = Command::new(bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn agent-compaction");
    {
        let mut stdin = child.stdin.take().expect("stdin pipe");
        stdin.write_all(stdin_data.as_bytes()).expect("write stdin");
    }
    child.wait_with_output().expect("wait agent-compaction")
}

#[test]
fn pre_compact_and_salience_alias_support_all_formats_and_transcript_types() {
    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let config_dir = dir.path().join("config");
    let log_file = dir.path().join("precompact.jsonl");

    // 1. Claude-style JSONL transcript with mutating tool, error, and multibyte UTF-8 text.
    let claude_jsonl = dir.path().join("claude-session.jsonl");
    let lines = [
        json!({
            "type": "user",
            "message": {"role": "user", "content": "Fix the authentication bug in src/auth.rs and add unit tests."}
        }),
        json!({
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Inspecting src/auth.rs now."},
                    {"type": "tool_use", "id": "t1", "name": "Edit", "input": {"file_path": "src/auth.rs"}}
                ]
            }
        }),
        json!({
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": true, "content": "Error: test_auth_token failed with exit code 1"}]
            }
        }),
        json!({
            "type": "user",
            "message": {"role": "user", "content": format!("Verify UTF-8 boundary truncation for auth tests: {}", "é".repeat(300))}
        }),
    ];
    fs::write(
        &claude_jsonl,
        lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();

    // Test default text output via `pre-compact`.
    let out_default = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--transcript",
            claude_jsonl.to_str().unwrap(),
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "default",
            "--threshold",
            "0.40",
            "--log-file",
            log_file.to_str().unwrap(),
        ],
        "",
    );
    assert!(out_default.status.success());
    let text_default = String::from_utf8(out_default.stdout).unwrap();
    assert!(
        text_default
            .contains("Pre-compaction salience highlights (include these in the checkpoint):")
    );
    assert!(text_default.contains("authentication bug"));
    assert!(text_default.contains("test_auth_token failed"));

    // Verify telemetry line was written.
    let tele_raw = fs::read_to_string(&log_file).unwrap();
    let tele_json: Value = serde_json::from_str(tele_raw.lines().next().unwrap()).unwrap();
    assert_eq!(tele_json["event"], "pre_compact");
    assert_eq!(tele_json["kind"], "compaction_salience");
    assert_eq!(tele_json["session_id"], "claude-session");

    // Test visible alias `salience` with `--format json`.
    let out_json = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "salience",
            "--transcript",
            claude_jsonl.to_str().unwrap(),
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "json",
            "--top",
            "2",
            "--threshold",
            "0.40",
        ],
        "",
    );
    assert!(out_json.status.success());
    let parsed: Value = serde_json::from_slice(&out_json.stdout).expect("json output");
    let kept = parsed["kept"].as_array().unwrap();
    assert_eq!(kept.len(), 2);
    // Chronological order preserved.
    assert!(kept[0]["index"].as_u64().unwrap() < kept[1]["index"].as_u64().unwrap());
    assert_eq!(parsed["meta"]["session_id"], "claude-session");

    // Test `--format claude` and `--format codex` via stdin `transcript_path`.
    for fmt in ["claude", "codex", "text"] {
        let stdin_payload = json!({
            "session_id": "sess-pipe",
            "transcript_path": claude_jsonl.to_str().unwrap(),
        })
        .to_string();
        let out = run_bin_with_stdin(
            &[
                "--config-dir",
                config_dir.to_str().unwrap(),
                "pre-compact",
                "--state-dir",
                state_dir.to_str().unwrap(),
                "--format",
                fmt,
                "--threshold",
                "0.40",
            ],
            &stdin_payload,
        );
        assert!(out.status.success(), "format {fmt} should succeed");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.contains("Pre-compaction salience highlights"),
            "format {fmt} stdout: {stdout}"
        );
    }

    // 2. Gemini JSON transcript (`contents`) with `--format gemini`.
    let gemini_json = dir.path().join("gemini.json");
    fs::write(
        &gemini_json,
        serde_json::to_string_pretty(&json!({
            "contents": [
                {"role": "user", "parts": [{"text": "Refactor the database connection pool and fix timeout error."}]},
                {"role": "model", "parts": [{"text": "Error: connection pool exhausted in src/db.rs"}]},
                {"role": "user", "parts": [{"text": "Apply the pool timeout fix and verify tests."}]}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let out_gemini = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "gemini",
            "--threshold",
            "0.40",
        ],
        &json!({
            "sessionId": "gem-1",
            "transcriptPath": gemini_json.to_str().unwrap()
        })
        .to_string(),
    );
    assert!(out_gemini.status.success());
    let gem_val: Value = serde_json::from_slice(&out_gemini.stdout).expect("gemini JSON");
    assert_eq!(
        gem_val["hookSpecificOutput"]["hookEventName"],
        "PreCompress"
    );
    assert!(
        gem_val["systemMessage"]
            .as_str()
            .unwrap()
            .contains("connection pool")
    );
    assert_eq!(
        gem_val["systemMessage"],
        gem_val["hookSpecificOutput"]["additionalContext"]
    );

    // 3. Codex JSONL transcript + inline `messages` array via stdin.
    let inline_stdin = json!({
        "conversation_id": "conv-inline",
        "messages": [
            {"role": "user", "content": "Implement retry backoff for HTTP client"},
            {"role": "assistant", "content": "Error: request timed out after 3000ms"}
        ]
    })
    .to_string();
    let out_inline = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "agy",
            "--threshold",
            "0.40",
        ],
        &inline_stdin,
    );
    assert!(out_inline.status.success());
    let agy_val: Value = serde_json::from_slice(&out_inline.stdout).expect("agy JSON");
    let injected = agy_val["injectSteps"][0]["systemMessage"]["systemMessage"]
        .as_str()
        .expect("agy injectSteps text");
    assert!(injected.contains("retry backoff"));
}

#[test]
fn pre_compact_includes_pinned_skills_and_dropin_hooks() {
    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let config_dir = dir.path().join("config");
    let skill_path = dir.path().join("deploy-skill").join("SKILL.md");
    fs::create_dir_all(skill_path.parent().unwrap()).unwrap();
    fs::write(
        &skill_path,
        "# Deploy Skill\nAlways run migrations first.\n",
    )
    .unwrap();

    // Pin skill into StateStore for session `sess-skills`.
    let pin_out = run_bin_with_stdin(
        &[
            "reload",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--session-id",
            "sess-skills",
            "pin",
            "deploy-skill",
            skill_path.to_str().unwrap(),
        ],
        "",
    );
    assert!(pin_out.status.success());

    // Install a `hooks.d/pre-compact/` drop-in returning extra_instructions and pinned_skills.
    #[cfg(unix)]
    {
        let hook_dir = config_dir.join("hooks.d").join("pre-compact");
        fs::create_dir_all(&hook_dir).unwrap();
        let hook_script = hook_dir.join("10-extra.sh");
        fs::write(
            &hook_script,
            "#!/bin/sh\ncat >/dev/null\nprintf '%s\\n' '{\"extra_instructions\":[\"Preserve open PR checklist.\"],\"pinned_skills\":[{\"name\":\"hook-skill\",\"path\":\"/skills/hook-skill/SKILL.md\"}]}'\n",
        )
        .unwrap();
        let mut perms = fs::metadata(&hook_script).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&hook_script, perms).unwrap();
    }

    let stdin_payload = json!({
        "session_id": "sess-skills",
        "messages": [
            {"role": "user", "content": "Finish the deployment script and verify migrations."}
        ]
    })
    .to_string();

    let out = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "default",
            "--threshold",
            "0.40",
        ],
        &stdin_payload,
    );
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("Active pinned skills to preserve:"));
    assert!(text.contains("deploy-skill"));

    #[cfg(unix)]
    {
        assert!(text.contains("Additional compaction instructions:"));
        assert!(text.contains("Preserve open PR checklist."));
        assert!(text.contains("hook-skill"));
    }
}

#[test]
fn pre_compact_agy_byte_step_gating_respects_min_and_step_bytes() {
    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let config_dir = dir.path().join("config");
    let transcript = dir.path().join("agy-conv.jsonl");

    // 1. Small file below min_bytes=500 -> returns `{}`.
    fs::write(
        &transcript,
        format!(
            "{}\n",
            json!({"role": "user", "content": "Short initial message"})
        ),
    )
    .unwrap();

    let stdin_payload = json!({
        "conversationId": "agy-gate-1",
        "transcriptPath": transcript.to_str().unwrap(),
    })
    .to_string();

    let out1 = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "agy",
            "--min-bytes",
            "500",
            "--step-bytes",
            "200",
            "--threshold",
            "0.40",
        ],
        &stdin_payload,
    );
    assert!(out1.status.success());
    assert_eq!(String::from_utf8(out1.stdout).unwrap().trim(), "{}");

    // 2. Grow file past min_bytes=500 -> fires and emits injectSteps.
    let mut content = fs::read_to_string(&transcript).unwrap();
    content.push_str(&format!(
        "{}\n",
        json!({"role": "user", "content": format!("Important architecture decision: {}", "x".repeat(520))})
    ));
    fs::write(&transcript, &content).unwrap();

    let out2 = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "agy",
            "--min-bytes",
            "500",
            "--step-bytes",
            "200",
            "--threshold",
            "0.40",
        ],
        &stdin_payload,
    );
    assert!(out2.status.success());
    let val2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert!(val2["injectSteps"][0]["systemMessage"]["systemMessage"].is_string());

    // 3. Grow by only ~60 bytes (< step_bytes=200) -> gated (`{}`).
    content.push_str(&format!(
        "{}\n",
        json!({"role": "assistant", "content": "Small follow-up"})
    ));
    fs::write(&transcript, &content).unwrap();

    let out3 = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "agy",
            "--min-bytes",
            "500",
            "--step-bytes",
            "200",
            "--threshold",
            "0.40",
        ],
        &stdin_payload,
    );
    assert!(out3.status.success());
    assert_eq!(String::from_utf8(out3.stdout).unwrap().trim(), "{}");

    // 4. Grow by > 200 bytes -> fires again.
    content.push_str(&format!(
        "{}\n",
        json!({"role": "user", "content": format!("Error: regression in step 4 {}", "y".repeat(250))})
    ));
    fs::write(&transcript, &content).unwrap();

    let out4 = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "agy",
            "--min-bytes",
            "500",
            "--step-bytes",
            "200",
            "--threshold",
            "0.40",
        ],
        &stdin_payload,
    );
    assert!(out4.status.success());
    let val4: Value = serde_json::from_slice(&out4.stdout).unwrap();
    assert!(
        val4["injectSteps"][0]["systemMessage"]["systemMessage"]
            .as_str()
            .unwrap()
            .contains("regression in step 4")
    );
}

#[test]
fn pre_compact_fails_open_on_malformed_stdin_and_missing_transcript() {
    let dir = TempDir::new().expect("tempdir");
    let config_dir = dir.path().join("config");

    // Malformed JSON stdin across formats.
    let out_claude = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--format",
            "claude",
        ],
        "{not valid json",
    );
    assert!(out_claude.status.success());
    assert!(
        String::from_utf8(out_claude.stdout)
            .unwrap()
            .trim()
            .is_empty()
    );

    let out_gemini = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--format",
            "gemini",
        ],
        "{not valid json",
    );
    assert!(out_gemini.status.success());
    assert_eq!(String::from_utf8(out_gemini.stdout).unwrap().trim(), "{}");

    let out_agy = run_bin_with_stdin(
        &[
            "--config-dir",
            config_dir.to_str().unwrap(),
            "pre-compact",
            "--format",
            "agy",
        ],
        &json!({"transcript_path": "/nonexistent/path/transcript.jsonl"}).to_string(),
    );
    assert!(out_agy.status.success());
    assert_eq!(String::from_utf8(out_agy.stdout).unwrap().trim(), "{}");
}

#[test]
fn reload_provider_envelopes_only_on_compact_and_track_stdin() {
    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let skill_dir = dir.path().join("rust-review");
    fs::create_dir_all(&skill_dir).unwrap();
    let skill_file = skill_dir.join("SKILL.md");
    fs::write(
        &skill_file,
        "# Rust Review\nAlways check clippy warnings.\n",
    )
    .unwrap();

    let custom_skill_file = dir.path().join("custom.md");
    fs::write(
        &custom_skill_file,
        "# Custom Skill\nKeep tests deterministic.\n",
    )
    .unwrap();

    // 1. Track skill via Claude PostToolUse Read payload (`default` format -> empty stdout).
    let claude_tool = json!({
        "session_id": "claude-s1",
        "tool_name": "Read",
        "tool_input": {
            "file_path": skill_file.to_str().unwrap()
        }
    })
    .to_string();
    let track_claude = run_bin_with_stdin(
        &[
            "reload",
            "track-stdin",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "default",
        ],
        &claude_tool,
    );
    assert!(track_claude.status.success());
    assert!(
        String::from_utf8(track_claude.stdout)
            .unwrap()
            .trim()
            .is_empty()
    );

    // 2. Track explicit Skill tool via Gemini AfterTool (`gemini` format -> `{}`).
    let gemini_tool = json!({
        "sessionId": "gem-s1",
        "toolName": "Skill",
        "toolInput": {
            "skill": "custom-review",
            "path": custom_skill_file.to_str().unwrap()
        }
    })
    .to_string();
    let track_gemini = run_bin_with_stdin(
        &[
            "reload",
            "track-stdin",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "gemini",
        ],
        &gemini_tool,
    );
    assert!(track_gemini.status.success());
    assert_eq!(String::from_utf8(track_gemini.stdout).unwrap().trim(), "{}");

    // 3. Track skill via `agy` PostToolUse (`conversation_id` + `Path`, `agy` format -> `{}`).
    let agy_tool = json!({
        "conversation_id": "agy-s1",
        "tool_name": "read_file",
        "tool_input": {
            "Path": skill_file.to_str().unwrap()
        }
    })
    .to_string();
    let track_agy = run_bin_with_stdin(
        &[
            "reload",
            "track-stdin",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "agy",
        ],
        &agy_tool,
    );
    assert!(track_agy.status.success());
    assert_eq!(String::from_utf8(track_agy.stdout).unwrap().trim(), "{}");

    // 4. Track skill via Codex stringified `arguments` (`json` format).
    let codex_tool = json!({
        "session_id": "codex-s1",
        "tool_name": "read_file",
        "arguments": json!({"path": skill_file.to_str().unwrap()}).to_string()
    })
    .to_string();
    let track_codex = run_bin_with_stdin(
        &[
            "reload",
            "track-stdin",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "json",
        ],
        &codex_tool,
    );
    assert!(track_codex.status.success());
    let codex_json: Value = serde_json::from_slice(&track_codex.stdout).unwrap();
    assert_eq!(codex_json["session_id"], "codex-s1");
    assert_eq!(codex_json["pinned"][0]["name"], "rust-review");

    // 5. Fail-open on malformed stdin and non-skill tool calls.
    let track_bad = run_bin_with_stdin(
        &[
            "reload",
            "track-stdin",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--format",
            "gemini",
        ],
        "not-json",
    );
    assert!(track_bad.status.success());
    assert_eq!(String::from_utf8(track_bad.stdout).unwrap().trim(), "{}");

    // 6. Emit `--format claude --hook-stdin --only-on-compact`:
    //    - `source: "startup"` -> `{}`
    //    - `source: "compact"` -> SessionStart additionalContext with reloaded skill
    let claude_startup = run_bin_with_stdin(
        &[
            "reload",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--hook-stdin",
            "--only-on-compact",
            "--format",
            "claude",
        ],
        &json!({"session_id": "claude-s1", "source": "startup"}).to_string(),
    );
    assert!(claude_startup.status.success());
    assert_eq!(
        String::from_utf8(claude_startup.stdout).unwrap().trim(),
        "{}"
    );

    let claude_compact = run_bin_with_stdin(
        &[
            "reload",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--hook-stdin",
            "--only-on-compact",
            "--format",
            "claude",
        ],
        &json!({"session_id": "claude-s1", "source": "compact"}).to_string(),
    );
    assert!(claude_compact.status.success());
    let claude_val: Value = serde_json::from_slice(&claude_compact.stdout).unwrap();
    assert_eq!(
        claude_val["hookSpecificOutput"]["hookEventName"],
        "SessionStart"
    );
    assert!(
        claude_val["hookSpecificOutput"]["additionalContext"]
            .as_str()
            .unwrap()
            .contains("Always check clippy warnings.")
    );

    // 7. Emit `--format gemini --hook-stdin` (auto-extracts `sessionId`).
    let gemini_reload = run_bin_with_stdin(
        &[
            "reload",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--hook-stdin",
            "--format",
            "gemini",
        ],
        &json!({"sessionId": "gem-s1", "trigger": "compaction"}).to_string(),
    );
    assert!(gemini_reload.status.success());
    let gemini_val: Value = serde_json::from_slice(&gemini_reload.stdout).unwrap();
    assert_eq!(
        gemini_val["hookSpecificOutput"]["hookEventName"],
        "SessionStart"
    );
    assert!(
        gemini_val["systemMessage"]
            .as_str()
            .unwrap()
            .contains("Keep tests deterministic.")
    );

    // 8. Emit `--format agy --hook-stdin` (auto-extracts `conversation_id`).
    let agy_reload = run_bin_with_stdin(
        &[
            "reload",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--hook-stdin",
            "--format",
            "agy",
        ],
        &json!({"conversation_id": "agy-s1"}).to_string(),
    );
    assert!(agy_reload.status.success());
    let agy_val: Value = serde_json::from_slice(&agy_reload.stdout).unwrap();
    assert!(
        agy_val["injectSteps"][0]["systemMessage"]["systemMessage"]
            .as_str()
            .unwrap()
            .contains("Always check clippy warnings.")
    );

    // 9. Empty session returns `{}` for claude/gemini/agy.
    for fmt in ["claude", "gemini", "agy"] {
        let empty_out = run_bin_with_stdin(
            &[
                "reload",
                "--state-dir",
                state_dir.to_str().unwrap(),
                "--session-id",
                "no-such-session",
                "--format",
                fmt,
            ],
            "",
        );
        assert!(empty_out.status.success());
        assert_eq!(String::from_utf8(empty_out.stdout).unwrap().trim(), "{}");
    }
}

#[test]
fn track_stdin_rejects_shell_command_and_unsafe_paths_and_dedupes_skill_pins() {
    let tmp = tempfile::tempdir().unwrap();
    let state_dir = tmp.path().join("state");
    let store = agent_compaction::reload::StateStore::new(&state_dir);

    // 1. Shell command referencing SKILL.md must NOT be pinned.
    let shell_payload = json!({
        "session_id": "s-shell",
        "tool_name": "Bash",
        "tool_input": { "command": "cat /path/to/foo/SKILL.md" }
    })
    .to_string();
    let out = run_bin_with_stdin(
        &[
            "reload",
            "track-stdin",
            "--state-dir",
            state_dir.to_str().unwrap(),
        ],
        &shell_payload,
    );
    assert!(out.status.success());
    let loaded = store.load_session("s-shell").unwrap();
    assert!(loaded.pinned_skills.is_empty());

    // 2. Traversal (../../SKILL.md, ..\SKILL.md) and NUL byte paths must NOT be pinned.
    for bad_path in [
        "../../SKILL.md",
        "foo\\..\\SKILL.md",
        "/skills/ok/SKILL.md\0evil",
    ] {
        let bad_payload = json!({
            "session_id": "s-bad",
            "tool_name": "Read",
            "tool_input": { "file_path": bad_path }
        })
        .to_string();
        let out = run_bin_with_stdin(
            &[
                "reload",
                "track-stdin",
                "--state-dir",
                state_dir.to_str().unwrap(),
            ],
            &bad_payload,
        );
        assert!(out.status.success());

        let bad_skill_payload = json!({
            "session_id": "s-bad",
            "tool_name": "Skill",
            "tool_input": { "skill": "evil", "path": bad_path }
        })
        .to_string();
        let out = run_bin_with_stdin(
            &[
                "reload",
                "track-stdin",
                "--state-dir",
                state_dir.to_str().unwrap(),
            ],
            &bad_skill_payload,
        );
        assert!(out.status.success());
    }
    let loaded = store.load_session("s-bad").unwrap();
    assert!(loaded.pinned_skills.is_empty());

    // 3. `./SKILL.md` derives `"skill"` instead of `"."`.
    let dot_payload = json!({
        "session_id": "s-dot",
        "tool_name": "Read",
        "tool_input": { "file_path": "./SKILL.md" }
    })
    .to_string();
    let out = run_bin_with_stdin(
        &[
            "reload",
            "track-stdin",
            "--state-dir",
            state_dir.to_str().unwrap(),
        ],
        &dot_payload,
    );
    assert!(out.status.success());
    let dot_state = store.load_session("s-dot").unwrap();
    assert_eq!(dot_state.pinned_skills.len(), 1);
    assert_eq!(dot_state.pinned_skills[0].name, "skill");
    assert_eq!(dot_state.pinned_skills[0].path, "./SKILL.md");

    // 4. Explicit `Skill` call with custom name + `SKILL.md` path produces only 1 pin with custom name.
    let skill_payload = json!({
        "session_id": "s-dedupe",
        "tool_name": "Skill",
        "tool_input": {
            "skill": "custom-name",
            "path": "/skills/dir-name/SKILL.md"
        }
    })
    .to_string();
    let out = run_bin_with_stdin(
        &[
            "reload",
            "track-stdin",
            "--state-dir",
            state_dir.to_str().unwrap(),
        ],
        &skill_payload,
    );
    assert!(out.status.success());
    let dedupe_state = store.load_session("s-dedupe").unwrap();
    assert_eq!(dedupe_state.pinned_skills.len(), 1);
    assert_eq!(dedupe_state.pinned_skills[0].name, "custom-name");
    assert_eq!(
        dedupe_state.pinned_skills[0].path,
        "/skills/dir-name/SKILL.md"
    );
}

#[test]
fn agy_watermark_resets_when_transcript_shrinks_below_min_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let state_dir = tmp.path().join("state");
    let transcript = tmp.path().join("transcript.jsonl");
    let store = agent_compaction::reload::StateStore::new(&state_dir);

    // Seed a watermark with last_bytes = 5000.
    store
        .save_watermark(&agent_compaction::reload::TranscriptWatermark {
            session_id: "agy-shrink".to_owned(),
            transcript_path: transcript.display().to_string(),
            last_bytes: 5000,
            updated_at: "2026-01-01T00:00:00Z".to_owned(),
        })
        .unwrap();

    // Write a tiny transcript below min_bytes (1000).
    let small_line = json!({"role": "user", "content": "hi"}).to_string();
    fs::write(&transcript, format!("{small_line}\n")).unwrap();
    let small_len = fs::metadata(&transcript).unwrap().len();
    assert!(small_len < 1000);

    let payload = json!({
        "conversation_id": "agy-shrink",
        "transcript_path": transcript.display().to_string(),
    })
    .to_string();

    let out = run_bin_with_stdin(
        &[
            "pre-compact",
            "--format",
            "agy",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--min-bytes",
            "1000",
            "--step-bytes",
            "2000",
        ],
        &payload,
    );
    assert!(out.status.success());

    // Watermark must have been reset to 0 so the next growth isn't blocked by stale 5000.
    let updated = store.load_watermark("agy-shrink").unwrap().unwrap();
    assert_eq!(updated.last_bytes, 0);
}
