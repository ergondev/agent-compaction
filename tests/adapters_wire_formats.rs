use std::collections::{BTreeSet, HashSet};

use serde_json::{Value, json};

use agent_compaction::adapters::{
    AnthropicAdapter, GeminiAdapter, IMAGE_EST_TOKENS, OpenAiChatAdapter, OpenAiResponsesAdapter,
    TranscriptAdapter, WireFormat, detect_adapter, detect_format, estimate_value_tokens,
    extract_tool_result_ids_any, extract_tool_use_ids_any,
};
use agent_compaction::engine::{CompactionPlan, CompactionStrategy, WireAdapter};
use agent_compaction::hooks::{CompactionTrigger, ProviderKind};
use agent_compaction::scoring::{SalienceCompactionStrategy, SalienceConfig};

#[test]
fn anthropic_lossless_roundtrip_and_media_estimation() {
    let huge_base64 = "A".repeat(40_000);
    let payload = json!({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 4096,
        "temperature": 0.2,
        "system": "You are a helpful coding assistant.",
        "custom_vendor_field": {"trace_id": "abc-123"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this screenshot"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": huge_base64
                        }
                    }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "checking layout", "signature": "sig_1"},
                    {"type": "tool_use", "id": "toolu_01", "name": "bash", "input": {"cmd": "ls"}}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": "Cargo.toml\nsrc"}
                ]
            }
        ]
    });

    assert_eq!(detect_format(&payload), WireFormat::Anthropic);
    let adapter = detect_adapter(&payload);
    assert_eq!(adapter.format(), WireFormat::Anthropic);

    let decoded = adapter.decode_payload(payload.clone()).expect("decode");
    assert_eq!(decoded.messages.len(), 3);
    assert!(decoded.overhead_tokens > 0);

    // Media-aware token estimation caps the 40k base64 image around IMAGE_EST_TOKENS instead of ~10,000 tokens.
    let img_msg_tokens = estimate_value_tokens(&decoded.messages[0]);
    assert!(
        (IMAGE_EST_TOKENS..IMAGE_EST_TOKENS + 500).contains(&img_msg_tokens),
        "expected media-capped estimate near {IMAGE_EST_TOKENS}, got {img_msg_tokens}"
    );

    let reencoded = adapter
        .encode_payload(decoded.envelope, decoded.messages)
        .expect("reencode");
    assert_eq!(reencoded, payload);
}

#[test]
fn openai_chat_roundtrip_and_tool_pairing() {
    let payload = json!({
        "model": "gpt-4.1",
        "stream": true,
        "extra_param": 42,
        "messages": [
            {"role": "developer", "content": "Follow repo rules."},
            {"role": "user", "content": "Check tests"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "run_tests", "arguments": "{}"}
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc",
                "content": "all tests passed"
            }
        ]
    });

    assert_eq!(detect_format(&payload), WireFormat::OpenAiChat);
    let adapter = OpenAiChatAdapter;
    let decoded = adapter.decode_payload(payload.clone()).expect("decode");
    assert_eq!(
        extract_tool_use_ids_any(&decoded.messages[2]),
        vec!["call_abc"]
    );
    assert_eq!(
        extract_tool_result_ids_any(&decoded.messages[3]),
        vec!["call_abc"]
    );

    let reencoded = adapter
        .encode_payload(decoded.envelope, decoded.messages)
        .expect("encode");
    assert_eq!(reencoded, payload);
}

#[test]
fn openai_responses_roundtrip_and_call_pairing() {
    let payload = json!({
        "model": "codex-1",
        "instructions": "Be concise.",
        "reasoning": {"effort": "medium"},
        "input": [
            {"type": "message", "role": "user", "content": "Run build"},
            {
                "type": "function_call",
                "call_id": "fc_99",
                "name": "shell",
                "arguments": "{\"cmd\":\"cargo check\"}"
            },
            {
                "type": "function_call_output",
                "call_id": "fc_99",
                "output": "Finished dev profile"
            }
        ]
    });

    assert_eq!(detect_format(&payload), WireFormat::OpenAiResponses);
    let adapter = OpenAiResponsesAdapter;
    let decoded = adapter.decode_payload(payload.clone()).expect("decode");
    assert!(decoded.overhead_tokens > 0);
    assert_eq!(
        extract_tool_use_ids_any(&decoded.messages[1]),
        vec!["fc_99"]
    );
    assert_eq!(
        extract_tool_result_ids_any(&decoded.messages[2]),
        vec!["fc_99"]
    );

    let reencoded = adapter
        .encode_payload(decoded.envelope, decoded.messages)
        .expect("encode");
    assert_eq!(reencoded, payload);
}

#[test]
fn gemini_top_level_and_nested_request_contents_roundtrip() {
    let top_level = json!({
        "systemInstruction": {"parts": [{"text": "System prompt"}]},
        "generationConfig": {"temperature": 0.1},
        "contents": [
            {"role": "user", "parts": [{"text": "List files"}]},
            {"role": "model", "parts": [{"functionCall": {"id": "g_1", "name": "ls", "args": {}}}]},
            {"role": "user", "parts": [{"functionResponse": {"id": "g_1", "name": "ls", "response": {"files": ["a.rs"]}}}]}
        ]
    });

    assert_eq!(detect_format(&top_level), WireFormat::Gemini);
    let adapter = GeminiAdapter;
    let dec1 = adapter
        .decode_payload(top_level.clone())
        .expect("decode top");
    assert_eq!(extract_tool_use_ids_any(&dec1.messages[1]), vec!["g_1"]);
    assert_eq!(extract_tool_result_ids_any(&dec1.messages[2]), vec!["g_1"]);
    assert_eq!(
        adapter
            .encode_payload(dec1.envelope, dec1.messages)
            .expect("enc top"),
        top_level
    );

    let nested = json!({
        "project": "demo-project",
        "model": "gemini-2.5-pro",
        "request": {
            "system_instruction": {"parts": [{"text": "Nested sys"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "Hello"}]},
                {"role": "model", "parts": [{"text": "Hi"}]}
            ]
        }
    });

    assert_eq!(detect_format(&nested), WireFormat::Gemini);
    let dec2 = adapter
        .decode_payload(nested.clone())
        .expect("decode nested");
    assert_eq!(dec2.messages.len(), 2);
    assert_eq!(
        adapter
            .encode_payload(dec2.envelope, dec2.messages)
            .expect("enc nested"),
        nested
    );
}

#[test]
fn transcript_jsonl_roundtrip_and_parent_uuid_chain_repair() {
    let raw_jsonl = [
        json!({"uuid": "u1", "parentUuid": null, "role": "user", "content": "start", "customMeta": 1}).to_string(),
        json!({"uuid": "u2", "parentUuid": "u1", "role": "assistant", "content": "middle dropped", "customMeta": 2}).to_string(),
        json!({"uuid": "u3", "parentUuid": "u2", "role": "user", "content": "end", "customMeta": 3}).to_string(),
    ]
    .join("\n");

    let decoded = TranscriptAdapter::decode_jsonl(&raw_jsonl).expect("decode jsonl");
    assert_eq!(
        detect_format(&Value::Array(decoded.clone())),
        WireFormat::Transcript
    );
    assert_eq!(decoded.len(), 3);

    // Simulate dropping middle message u2 and verify parentUuid chain is repaired to u1.
    let mut compacted = vec![decoded[0].clone(), decoded[2].clone()];
    TranscriptAdapter::repair_parent_uuid_chain(&decoded, &mut compacted);
    assert_eq!(compacted[1]["parentUuid"], "u1");
    assert_eq!(compacted[1]["customMeta"], 3);

    let encoded = TranscriptAdapter::encode_jsonl(&compacted).expect("encode jsonl");
    let reparsed = TranscriptAdapter::decode_jsonl(&encoded).expect("reparse jsonl");
    assert_eq!(reparsed, compacted);
}

#[test]
fn compaction_never_orphans_tool_use_or_tool_result_pairs() {
    let messages = vec![
        json!({"role": "user", "content": "old request"}),
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_old", "name": "search", "input": {"q": "foo"}}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_old", "content": "X".repeat(2000)}]
        }),
        json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_recent", "name": "search", "input": {"q": "bar"}}]
        }),
        json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_recent", "content": "recent result"}]
        }),
        json!({"role": "assistant", "content": "done"}),
    ];

    let strategy = SalienceCompactionStrategy::with_heuristic(SalienceConfig {
        preserve_recent: 2, // Lands on index 4 (a tool_result!), so safe_tail must pull index 3 in too!
        keep_threshold: 0.9,
        abridge_threshold: 0.8,
        ..SalienceConfig::default()
    });

    let protect_indices = BTreeSet::new();
    let protect_ids = HashSet::new();
    let plan = CompactionPlan {
        provider: ProviderKind::Claude,
        model: "claude-sonnet",
        trigger: CompactionTrigger::Auto,
        target_tokens: 150,
        messages: &messages,
        protect_indices: &protect_indices,
        protect_tool_use_ids: &protect_ids,
        pinned_context: &[],
    };

    let output = strategy.compact(&plan).expect("compact");

    // Verify every tool_result in the output has its matching tool_use in the output (and vice versa).
    let uses: HashSet<String> = output
        .messages
        .iter()
        .flat_map(extract_tool_use_ids_any)
        .collect();
    let results: HashSet<String> = output
        .messages
        .iter()
        .flat_map(extract_tool_result_ids_any)
        .collect();
    assert_eq!(
        uses, results,
        "tool_use and tool_result IDs must stay strictly paired"
    );
    assert!(uses.contains("toolu_recent"));

    // Verify AnthropicAdapter can encode the output cleanly.
    let encoded = AnthropicAdapter
        .encode_messages(output.messages)
        .expect("encode");
    assert!(encoded["messages"].is_array());
}

#[test]
fn base64_data_uri_check_handles_multibyte_utf8_past_byte_96() {
    // Place a 4-byte emoji spanning byte index 96 so slicing `s[..96]` would panic.
    let mut s = String::from("data:");
    s.push_str(&"a".repeat(89)); // 5 + 89 = 94 bytes
    s.push('😀'); // bytes 94..98 (spans byte 96)
    s.push_str(&"b".repeat(200));
    assert!(s.len() > 256);

    let tokens = estimate_value_tokens(&json!(s));
    assert!(tokens > 0);
}

#[test]
fn openai_responses_compaction_preserves_valid_types_in_function_call_output_array() {
    use agent_compaction::engine::{
        CompactionEngine, CompactionError, CompactionRequest, DeterministicOverflowFallback,
    };
    use agent_compaction::hooks::{HookDiscoveryConfig, HookRunner};
    use agent_compaction::scoring::{SalienceScorer, ScoreRequest};
    use std::collections::HashMap;

    struct FixedAbridgeScorer;
    impl SalienceScorer for FixedAbridgeScorer {
        fn score(&self, request: &ScoreRequest) -> Result<HashMap<String, f64>, CompactionError> {
            Ok(request
                .candidates
                .iter()
                .map(|c| (c.id.clone(), 0.35))
                .collect())
        }
    }

    let payload = json!({
        "model": "gpt-6.2-sol",
        "instructions": "Be concise.",
        "input": [
            {"type": "message", "role": "user", "content": "Inspect the attached PDF report and screenshot."},
            {
                "type": "function_call",
                "call_id": "fc_attach_1",
                "name": "read_attachments",
                "arguments": "{\"paths\":[\"r.pdf\",\"s.png\"]}"
            },
            {
                "type": "function_call_output",
                "call_id": "fc_attach_1",
                "output": [
                    {"type": "input_text", "text": "Loaded report r.pdf and screenshot s.png"},
                    {"type": "input_file", "filename": "r.pdf", "file_data": "A".repeat(4096)},
                    {"type": "input_image", "image_url": format!("data:image/png;base64,{}", "B".repeat(4096))}
                ]
            },
            {"type": "message", "role": "user", "content": "Summarize the key findings."}
        ]
    });

    let adapter = OpenAiResponsesAdapter;
    let decoded = adapter.decode_payload(payload).expect("decode responses");
    let strategy = SalienceCompactionStrategy::new(
        Box::new(FixedAbridgeScorer),
        SalienceConfig {
            preserve_recent: 1,
            ..SalienceConfig::default()
        },
    );
    let engine = CompactionEngine::new(
        HookRunner::from_config(&HookDiscoveryConfig::disabled()),
        Box::new(OpenAiResponsesAdapter),
        Box::new(strategy),
        Some(Box::new(DeterministicOverflowFallback)),
    );

    let res = engine.compact(CompactionRequest {
        compaction_id: None,
        session_id: "sess-openai-responses-input-file".to_owned(),
        thread_id: None,
        parent_thread_id: None,
        run_id: None,
        project: None,
        provider: ProviderKind::Codex,
        model: "gpt-6.2-sol".to_owned(),
        trigger: CompactionTrigger::Auto,
        tokens_before: None,
        target_tokens: 100_000,
        cwd: None,
        transcript_path: None,
        issue_ids: Vec::new(),
        active_skills: Vec::new(),
        rehydrate_budget_tokens: None,
        profile: None,
        pinned_context: Vec::new(),
        messages: decoded.messages,
    });

    let encoded = adapter
        .encode_payload(decoded.envelope, res.messages)
        .expect("encode responses");
    let input = encoded["input"].as_array().expect("input array");
    let fc_out = input
        .iter()
        .find(|item| {
            item.get("type").and_then(Value::as_str) == Some("function_call_output")
                && item.get("call_id").and_then(Value::as_str) == Some("fc_attach_1")
        })
        .expect("expected abridged function_call_output");
    let output_items = fc_out["output"]
        .as_array()
        .expect("function_call_output.output array");
    assert_eq!(output_items.len(), 3);
    for item in output_items {
        let ty = item.get("type").and_then(Value::as_str);
        assert!(
            matches!(ty, Some("input_text" | "input_image" | "input_file")),
            "function_call_output.output[] item must have a valid OpenAI Responses type, got: {item}"
        );
    }
    assert_eq!(output_items[1]["type"], "input_text");
    assert_eq!(
        output_items[1]["text"],
        "[file omitted by compaction: r.pdf]"
    );
    assert_eq!(output_items[2]["type"], "input_text");
    assert_eq!(output_items[2]["text"], "[image omitted by compaction]");
}
