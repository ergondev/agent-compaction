use serde_json::json;

use agent_compaction::engine::{
    CompactionEngine, CompactionError, CompactionPlan, CompactionRequest, CompactionStrategy,
    DeterministicOverflowFallback, GenericWireAdapter, StrategyOutput,
};
use agent_compaction::hooks::{CompactionOutcome, CompactionTrigger, HookRunner, ProviderKind};
use agent_compaction::scoring::{SalienceCompactionStrategy, SalienceConfig, fold_short_narration};
use agent_compaction::skills::{
    detect_protected_skill_spans, is_skill_md_path, is_skill_read_tool_name, is_skill_tool_name,
};

#[test]
fn detects_skill_tool_mcp_prefixed_reads_and_markers_093_parity() {
    assert!(is_skill_tool_name("Skill"));
    assert!(is_skill_tool_name("mcp__agent__skill"));
    assert!(is_skill_read_tool_name("read"));
    assert!(is_skill_read_tool_name("read_file"));
    assert!(is_skill_read_tool_name("readfile"));
    assert!(is_skill_read_tool_name("view_file"));
    assert!(is_skill_read_tool_name("read_text_file"));
    assert!(is_skill_read_tool_name("get_file_contents"));
    assert!(is_skill_read_tool_name("mcp__filesystem__read_file"));
    assert!(is_skill_read_tool_name("mcp__fs__read_text_file"));
    assert!(is_skill_read_tool_name("mcp__repo__get_file_contents"));
    assert!(!is_skill_read_tool_name("write_file"));

    assert!(is_skill_md_path("/workspace/skills/rust/SKILL.md"));
    assert!(is_skill_md_path("SKILL.md"));
    assert!(is_skill_md_path("C:\\skills\\deploy\\SKILL.md"));
    assert!(!is_skill_md_path("/workspace/README.md"));

    let messages = vec![
        // 0: normal message (unprotected)
        json!({"role": "user", "content": "regular prompt"}),
        // 1 & 2: Skill tool call + paired tool_result
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t_skill", "name": "Skill", "input": {"skill": "deploy"}}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t_skill", "content": "Deploy skill body"}]
        }),
        // 3 & 4: MCP-prefixed file-read call targeting SKILL.md + paired tool_result
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t_mcp_read", "name": "mcp__filesystem__read_text_file", "input": {"path": "/skills/rust/SKILL.md"}}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t_mcp_read", "content": "# Rust Skill"}]
        }),
        // 5 & 6: Normal file read targeting README.md (must NOT be protected)
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t_readme", "name": "read_file", "input": {"file_path": "/repo/README.md"}}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t_readme", "content": "Normal readme"}]
        }),
        // 7: <pinned_skill> marker message
        json!({"role": "assistant", "content": "<pinned_skill name=\"sec\">Always validate inputs</pinned_skill>"}),
        // 8: <reloaded_skill> marker message
        json!({"role": "user", "content": "<reloaded_skill name=\"ops\">Run checks first</reloaded_skill>"}),
    ];

    let protection = detect_protected_skill_spans(&messages, &[]);
    for expected in [1usize, 2, 3, 4, 7, 8] {
        assert!(
            protection.is_protected(expected),
            "expected index {expected} to be protected"
        );
    }
    for unprotected in [0usize, 5, 6] {
        assert!(
            !protection.is_protected(unprotected),
            "expected index {unprotected} NOT to be protected"
        );
    }
    assert!(protection.protected_tool_ids.contains("t_skill"));
    assert!(protection.protected_tool_ids.contains("t_mcp_read"));
    assert!(!protection.protected_tool_ids.contains("t_readme"));
}

#[test]
fn skill_spans_survive_salience_compaction_narration_folding_and_overflow_fallback() {
    let skill_text = "<pinned_skill name=\"core\">NEVER DROP OR TRUNCATE THIS SKILL</pinned_skill>";
    let skill_result_body = "Important SKILL.md rules: ".to_owned() + &"rule ".repeat(200);

    let messages = vec![
        json!({"role": "assistant", "content": "Checking status."}),
        json!({"role": "assistant", "content": "Still checking."}),
        json!({"role": "assistant", "content": skill_text}),
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t_view", "name": "mcp__editor__view_file", "input": {"AbsolutePath": "/skills/test/SKILL.md"}}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t_view", "content": skill_result_body}]
        }),
        json!({"role": "assistant", "content": "Boring filler ".repeat(120)}),
        json!({"role": "user", "content": "Final question"}),
    ];

    // 1) Narration folding must never fold the short <pinned_skill> message.
    let folded = fold_short_narration(messages.clone(), &Default::default(), 1, 400);
    assert!(folded.iter().any(|m| m["content"] == skill_text));

    // 2) Full engine with aggressive salience compaction preserves all skill spans verbatim.
    let engine = CompactionEngine::new(
        HookRunner::default(),
        Box::new(GenericWireAdapter::new(ProviderKind::Claude)),
        Box::new(SalienceCompactionStrategy::with_heuristic(SalienceConfig {
            preserve_recent: 1,
            keep_threshold: 0.99,
            abridge_threshold: 0.95,
            ..SalienceConfig::default()
        })),
        Some(Box::new(DeterministicOverflowFallback)),
    );

    let result = engine.compact(CompactionRequest {
        compaction_id: None,
        session_id: "s1".to_owned(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ProviderKind::Claude,
        model: "claude-sonnet".to_owned(),
        trigger: CompactionTrigger::Auto,
        tokens_before: None,
        target_tokens: 450,
        cwd: None,
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: Vec::new(),
        rehydrate_budget_tokens: None,
        profile: None,
        pinned_context: Vec::new(),
        messages: messages.clone(),
    });

    assert_eq!(result.outcome, CompactionOutcome::Applied);
    assert!(result.messages.iter().any(|m| m["content"] == skill_text));
    assert!(
        result
            .messages
            .iter()
            .any(|m| m.to_string().contains(&skill_result_body)),
        "SKILL.md tool_result must survive verbatim without truncation"
    );

    // 3) Overflow fallback (when primary strategy fails) also preserves skill spans verbatim.
    struct AlwaysFail;
    impl CompactionStrategy for AlwaysFail {
        fn compact(&self, _plan: &CompactionPlan<'_>) -> Result<StrategyOutput, CompactionError> {
            Err(CompactionError::StrategyFailed("boom".to_owned()))
        }
    }
    let fb_engine = CompactionEngine::new(
        HookRunner::default(),
        Box::new(GenericWireAdapter::new(ProviderKind::Claude)),
        Box::new(AlwaysFail),
        Some(Box::new(DeterministicOverflowFallback)),
    );
    let fb_res = fb_engine.compact(CompactionRequest {
        compaction_id: None,
        session_id: "s2".to_owned(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ProviderKind::Claude,
        model: "claude-sonnet".to_owned(),
        trigger: CompactionTrigger::Overflow,
        tokens_before: None,
        target_tokens: 450,
        cwd: None,
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: Vec::new(),
        rehydrate_budget_tokens: None,
        profile: None,
        pinned_context: Vec::new(),
        messages,
    });
    assert_eq!(fb_res.outcome, CompactionOutcome::Fallback);
    assert!(fb_res.messages.iter().any(|m| m["content"] == skill_text));
    assert!(
        fb_res
            .messages
            .iter()
            .any(|m| m.to_string().contains(&skill_result_body))
    );
}

#[test]
fn idless_gemini_function_response_consumes_pending_skill_match() {
    let messages = vec![
        json!({
            "role": "model",
            "parts": [{
                "functionCall": {
                    "name": "read_file",
                    "args": { "path": "/repo/skills/alpha/SKILL.md" }
                }
            }]
        }),
        json!({
            "role": "user",
            "parts": [{
                "functionResponse": {
                    "name": "read_file",
                    "response": { "content": "skill instructions" }
                }
            }]
        }),
        json!({
            "role": "model",
            "parts": [{
                "functionCall": {
                    "name": "read_file",
                    "args": { "path": "/repo/src/main.rs" }
                }
            }]
        }),
        json!({
            "role": "user",
            "parts": [{
                "functionResponse": {
                    "name": "read_file",
                    "response": { "content": "fn main() {}" }
                }
            }]
        }),
    ];

    let set = detect_protected_skill_spans(&messages, &[]);
    assert!(set.is_protected(0));
    assert!(set.is_protected(1));
    assert!(!set.is_protected(2));
    assert!(!set.is_protected(3));
}
