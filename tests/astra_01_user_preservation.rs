use std::collections::{BTreeSet, HashSet};

use serde_json::{Value, json};

use agent_compaction::adapters::OpenAiResponsesAdapter;
use agent_compaction::engine::{
    CompactionEngine, CompactionPlan, CompactionRequest, DeterministicOverflowFallback,
    OverflowFallback,
};
use agent_compaction::hooks::{CompactionTrigger, DiscoveredHooks, HookRunner, ProviderKind};
use agent_compaction::scoring::{SalienceCompactionStrategy, SalienceConfig};

const UNIQUE_DESTINATION: &str = "DEST_PATH=/workspace/reports/astra-stage2-final-summary.json";
const TARGET_TOKENS: u64 = 108_800;

/// Builds a 2,759-character user mandate containing `"DO NOT EDIT"` near the start and
/// `UNIQUE_DESTINATION` at byte offset ~1,200.
fn build_user_mandate() -> String {
    let prefix = "TASK MANDATE: Audit the service configuration, collect status snapshots across all subsystems, and compile a concise summary report. DO NOT EDIT any production source file, schema definition, or deployment manifest during this run. ";
    let mut text = String::from(prefix);
    let pad_unit = "Check telemetry counters, verify latency baselines, and record any anomalies without modifying workspace state. ";
    while text.len() + pad_unit.len() <= 1_195 {
        text.push_str(pad_unit);
    }
    while text.len() < 1_200 {
        text.push(' ');
    }
    assert_eq!(text.len(), 1_200);
    text.push_str(UNIQUE_DESTINATION);
    text.push_str(". ");
    let suffix_unit = "Preserve all exact identifiers, command results, and diagnostic notes verbatim for the final deliverable. ";
    while text.len() + suffix_unit.len() <= 2_759 {
        text.push_str(suffix_unit);
    }
    while text.len() < 2_759 {
        text.push('.');
    }
    assert_eq!(text.len(), 2_759);
    text
}

/// Builds an OpenAI Responses `input[]` sequence with 1 leading user mandate and 900 `read_status`
/// `function_call` + `function_call_output` pairs (~480-char outputs each).
fn build_replay_messages(output_prefix: &str) -> (String, Vec<Value>) {
    let mandate = build_user_mandate();
    let mut input = Vec::with_capacity(1 + 900 * 2);
    input.push(json!({
        "type": "message",
        "role": "user",
        "content": [{
            "type": "input_text",
            "text": mandate
        }]
    }));

    let filler = "service=worker state=healthy latency_ms=12 queue_depth=0 cpu_pct=14 mem_pct=38 uptime_s=86400 ";
    for i in 0..900 {
        let call_id = format!("call_status_{i:04}");
        input.push(json!({
            "type": "function_call",
            "call_id": call_id,
            "name": "read_status",
            "arguments": format!("{{\"shard\":{i}}}")
        }));
        let mut output = format!("{output_prefix} shard={i:04} ");
        while output.len() < 480 {
            output.push_str(filler);
        }
        output.truncate(480);
        input.push(json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": output
        }));
    }

    (mandate, input)
}

fn build_engine() -> CompactionEngine {
    let strategy = SalienceCompactionStrategy::with_heuristic(SalienceConfig::default());
    CompactionEngine::new(
        HookRunner::new(DiscoveredHooks::default()),
        Box::new(OpenAiResponsesAdapter),
        Box::new(strategy),
        Some(Box::new(DeterministicOverflowFallback)),
    )
}

fn make_request(messages: Vec<Value>) -> CompactionRequest {
    CompactionRequest {
        compaction_id: None,
        session_id: "astra-01-replay".to_owned(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ProviderKind::Codex,
        model: "gpt-6.3-astra".to_owned(),
        trigger: CompactionTrigger::Auto,
        tokens_before: None,
        target_tokens: TARGET_TOKENS,
        cwd: None,
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: Vec::new(),
        rehydrate_budget_tokens: None,
        profile: None,
        pinned_context: Vec::new(),
        messages,
    }
}

fn extract_first_user_text(messages: &[Value]) -> &str {
    let first = messages
        .iter()
        .find(|item| item.get("role").and_then(Value::as_str) == Some("user"))
        .expect("user message must survive compaction");
    first["content"][0]["text"]
        .as_str()
        .expect("input_text string")
}

#[test]
fn astra_01_variant_a_exit_code_zero_preserves_user_mandate_byte_for_byte() {
    let (mandate, messages) = build_replay_messages("Exit code: 0");
    let engine = build_engine();

    let res = engine.compact(make_request(messages));
    assert!(
        res.tokens_after < res.tokens_before,
        "expected compaction to reduce tokens (before={}, after={})",
        res.tokens_before,
        res.tokens_after
    );

    let preserved = extract_first_user_text(&res.messages);
    assert_eq!(preserved.len(), 2_759);
    assert_eq!(preserved, mandate);
    assert!(preserved.contains("DO NOT EDIT"));
    assert!(preserved.contains(UNIQUE_DESTINATION));

    // Repeated compaction idempotency check on the output of Variant A.
    let res2 = engine.compact(make_request(res.messages));
    let preserved_after_second = extract_first_user_text(&res2.messages);
    assert_eq!(preserved_after_second.len(), 2_759);
    assert_eq!(preserved_after_second, mandate);
}

#[test]
fn astra_01_variant_b_status_ok_preserves_user_mandate_byte_for_byte() {
    let (mandate, messages) = build_replay_messages("Status is OK");
    let engine = build_engine();

    let res = engine.compact(make_request(messages));
    assert!(
        res.tokens_after < res.tokens_before,
        "expected compaction to reduce tokens (before={}, after={})",
        res.tokens_before,
        res.tokens_after
    );

    let preserved = extract_first_user_text(&res.messages);
    assert_eq!(preserved.len(), 2_759);
    assert_eq!(preserved, mandate);
    assert!(preserved.contains("DO NOT EDIT"));
    assert!(preserved.contains(UNIQUE_DESTINATION));
}

#[test]
fn astra_01_variant_c_deterministic_overflow_fallback_preserves_user_mandate_byte_for_byte() {
    let (mandate, messages) = build_replay_messages("Status is OK");
    let protect_indices = BTreeSet::new();
    let protect_tool_use_ids = HashSet::new();

    // Tight target forces Phases 1, 2, and 3 of DeterministicOverflowFallback.
    let plan = CompactionPlan {
        provider: ProviderKind::Codex,
        model: "gpt-6.3-astra",
        trigger: CompactionTrigger::Overflow,
        target_tokens: 1_500,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_tool_use_ids,
        pinned_context: &[],
    };

    let out = DeterministicOverflowFallback
        .fallback(&plan)
        .expect("deterministic overflow fallback succeeds");
    let preserved = extract_first_user_text(&out.messages);
    assert_eq!(preserved.len(), 2_759);
    assert_eq!(preserved, mandate);
    assert!(preserved.contains("DO NOT EDIT"));
    assert!(preserved.contains(UNIQUE_DESTINATION));
}
