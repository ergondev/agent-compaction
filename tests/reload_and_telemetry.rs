use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

use clap::Parser;
use serde_json::{Value, json};
use tempfile::TempDir;

use agent_compaction::cli::{self, Cli};
use agent_compaction::hooks::{
    CompactionOutcome, CompactionTrigger, HOOK_SCHEMA_VERSION_V1, HookEvent, PostCompactInput,
    PostCompactOutput, ProviderKind,
};
use agent_compaction::telemetry::{CompactionTelemetryEvent, DEFAULT_TELEMETRY_SCHEMA};

#[test]
fn reload_cli_pin_unpin_list_state_context_and_budgeted_emission() {
    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let skill_a = dir.path().join("alpha-SKILL.md");
    let skill_b = dir.path().join("beta-SKILL.md");

    fs::write(
        &skill_a,
        "# Alpha Skill\nAlways run tests before committing.\n",
    )
    .unwrap();
    fs::write(&skill_b, format!("# Beta Skill\n{}", "é".repeat(500))).unwrap();

    let state_dir_str = state_dir.to_str().unwrap();
    let skill_a_str = skill_a.to_str().unwrap();
    let skill_b_str = skill_b.to_str().unwrap();

    // Pin two skills for session s1.
    cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "pin",
        "alpha",
        skill_a_str,
    ]))
    .expect("pin alpha");

    cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "pin",
        "beta",
        skill_b_str,
    ]))
    .expect("pin beta");

    // List pinned skills.
    let list_out = cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "list",
    ]))
    .expect("list skills");
    let list_json: Value = serde_json::from_str(&list_out).unwrap();
    assert_eq!(list_json["pinned_skills"].as_array().unwrap().len(), 2);

    // Persist STATE_CONTEXT JSON.
    cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "set-state",
        "--json",
        r#"{"branch":"phase3","step":"reload"}"#,
    ]))
    .expect("set-state");

    let get_state_out = cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "get-state",
    ]))
    .expect("get-state");
    let get_state_json: Value = serde_json::from_str(&get_state_out).unwrap();
    assert_eq!(get_state_json["branch"], "phase3");

    // Emit PostCompactOutput JSON with budget cap (beta is large UTF-8 so it truncates safely).
    let emit_json_out = cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "--format",
        "json",
        "--budget-tokens",
        "120",
    ]))
    .expect("emit json");
    let post_out: PostCompactOutput =
        serde_json::from_str(&emit_json_out).expect("PostCompactOutput");
    assert!(
        post_out
            .rehydrate_blocks
            .iter()
            .any(|b| b.id == "state-context" && b.text.contains("<state_context>"))
    );
    assert!(post_out.rehydrate_blocks.iter().any(|b| {
        b.id == "reload-skill:alpha"
            && b.text.contains("<reloaded_skill name=\"alpha\"")
            && b.text.contains("Always run tests before committing.")
            && b.text.contains("</reloaded_skill>")
    }));

    // Emit raw text format.
    let emit_text_out = cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "--format",
        "text",
        "--budget-tokens",
        "500",
    ]))
    .expect("emit text");
    assert!(emit_text_out.contains("<state_context>"));
    assert!(emit_text_out.contains("<reloaded_skill name=\"alpha\""));
    assert!(emit_text_out.contains("<reloaded_skill name=\"beta\""));

    // Unpin beta and verify list shrinks to 1.
    let unpin_out = cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "unpin",
        "beta",
    ]))
    .expect("unpin beta");
    let unpin_json: Value = serde_json::from_str(&unpin_out).unwrap();
    assert_eq!(unpin_json["removed"], true);

    let list_after = cli::run(Cli::parse_from([
        "agent-compaction",
        "reload",
        "--state-dir",
        state_dir_str,
        "--session-id",
        "s1",
        "list",
    ]))
    .expect("list after unpin");
    let list_after_json: Value = serde_json::from_str(&list_after).unwrap();
    assert_eq!(
        list_after_json["pinned_skills"].as_array().unwrap().len(),
        1
    );
}

#[test]
fn reload_binary_works_as_post_compact_hook_stdin_dropin() {
    let dir = TempDir::new().expect("tempdir");
    let state_dir = dir.path().join("state");
    let skill_path = dir.path().join("SKILL.md");
    fs::write(&skill_path, "# Drop-in Skill\nVerify everything.\n").unwrap();

    let bin = env!("CARGO_BIN_EXE_agent-compaction");

    // Pin skill via binary.
    let pin_status = Command::new(bin)
        .args([
            "reload",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--session-id",
            "thread-42",
            "pin",
            "dropin",
            skill_path.to_str().unwrap(),
        ])
        .status()
        .expect("run pin");
    assert!(pin_status.success());

    // Pipe a v1 PostCompactInput payload into `agent-compaction reload --hook-stdin --format json`.
    let hook_input = PostCompactInput {
        schema_version: HOOK_SCHEMA_VERSION_V1,
        event: HookEvent::PostCompact,
        compaction_id: "cmp_01hooktest".to_owned(),
        session_id: "sess-1".to_owned(),
        thread_id: Some("thread-42".to_owned()),
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ProviderKind::Claude,
        model: "sonnet".to_owned(),
        trigger: CompactionTrigger::Auto,
        outcome: CompactionOutcome::Applied,
        reason: None,
        tokens_before: 100_000,
        tokens_after: 40_000,
        duration_ms: 50,
        cwd: None,
        transcript_path: None,
        compacted_summary: None,
        rehydrate_budget_tokens: Some(2_000),
        active_skills: Vec::new(),
        evicted_items: Vec::new(),
        metadata: serde_json::Map::new(),
    };

    let mut child = Command::new(bin)
        .args([
            "reload",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "--hook-stdin",
            "--format",
            "json",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn reload hook");

    {
        let mut stdin = child.stdin.take().unwrap();
        stdin
            .write_all(serde_json::to_string(&hook_input).unwrap().as_bytes())
            .unwrap();
    }

    let output = child.wait_with_output().expect("wait reload hook");
    assert!(output.status.success());
    let parsed: PostCompactOutput =
        serde_json::from_slice(&output.stdout).expect("parse PostCompactOutput");
    assert_eq!(parsed.reload_skills.len(), 1);
    assert_eq!(parsed.reload_skills[0].name, "dropin");
    assert!(
        parsed.rehydrate_blocks[0]
            .text
            .contains("Verify everything.")
    );
}

#[test]
fn telemetry_jsonl_sink_emits_default_and_custom_schema_events() {
    let dir = TempDir::new().expect("tempdir");
    let transcript = dir.path().join("transcript.json");
    let log_default = dir.path().join("default.jsonl");
    let log_custom = dir.path().join("custom.jsonl");

    let messages: Vec<Value> = (0..10)
        .map(|i| {
            json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": format!("message-{i} {}", "word ".repeat(40))
            })
        })
        .collect();
    fs::write(&transcript, serde_json::to_string(&messages).unwrap()).unwrap();

    // Run compact with default schema (`agent-compaction/v1`).
    cli::run(Cli::parse_from([
        "agent-compaction",
        "--config-dir",
        dir.path().to_str().unwrap(),
        "compact",
        "--input",
        transcript.to_str().unwrap(),
        "--provider",
        "claude",
        "--model",
        "sonnet",
        "--session-id",
        "tele-1",
        "--target-tokens",
        "120",
        "--log-file",
        log_default.to_str().unwrap(),
    ]))
    .expect("compact default schema");

    let raw_default = fs::read_to_string(&log_default).unwrap();
    let event_default: CompactionTelemetryEvent =
        serde_json::from_str(raw_default.lines().next().unwrap()).unwrap();
    assert_eq!(event_default.schema, DEFAULT_TELEMETRY_SCHEMA);
    assert_eq!(event_default.session_id, "tele-1");
    assert_eq!(event_default.provider, ProviderKind::Claude);
    assert_eq!(event_default.model, "sonnet");
    assert!(event_default.timestamp.ends_with('Z'));
    assert!(event_default.tokens_before > 0);

    // Run compact with custom schema (`t3.compaction/v1`).
    cli::run(Cli::parse_from([
        "agent-compaction",
        "--config-dir",
        dir.path().to_str().unwrap(),
        "compact",
        "--input",
        transcript.to_str().unwrap(),
        "--provider",
        "gemini",
        "--model",
        "gemini-pro",
        "--session-id",
        "tele-2",
        "--target-tokens",
        "120",
        "--log-file",
        log_custom.to_str().unwrap(),
        "--log-schema",
        "t3.compaction/v1",
    ]))
    .expect("compact custom schema");

    let raw_custom = fs::read_to_string(&log_custom).unwrap();
    let event_custom: CompactionTelemetryEvent =
        serde_json::from_str(raw_custom.lines().next().unwrap()).unwrap();
    assert_eq!(event_custom.schema, "t3.compaction/v1");
    assert_eq!(event_custom.session_id, "tele-2");
    assert_eq!(event_custom.provider, ProviderKind::Gemini);
    assert_eq!(event_custom.model, "gemini-pro");
}
