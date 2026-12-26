use std::fs;
use std::io::{BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{Value, json};
use tempfile::tempdir;

struct McpTestClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl McpTestClient {
    fn spawn(extra_args: &[&str]) -> Self {
        let bin = env!("CARGO_BIN_EXE_agent-compaction");
        let mut cmd = Command::new(bin);
        cmd.arg("mcp")
            .args(extra_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn agent-compaction mcp");
        let stdin = child.stdin.take().expect("stdin pipe");
        let stdout = BufReader::new(child.stdout.take().expect("stdout pipe"));
        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn send_line(&mut self, line: &str) {
        self.stdin.write_all(line.as_bytes()).expect("write line");
        self.stdin.write_all(b"\n").expect("write newline");
        self.stdin.flush().expect("flush stdin");
    }

    fn send_json(&mut self, value: &Value) {
        let line = serde_json::to_string(value).expect("serialize JSON-RPC");
        self.send_line(&line);
    }

    fn recv_json(&mut self) -> Value {
        let mut line = String::new();
        let n = self.stdout.read_line(&mut line).expect("read stdout line");
        assert!(n > 0, "unexpected EOF from MCP server stdout");
        serde_json::from_str(line.trim()).unwrap_or_else(|e| {
            panic!("MCP server emitted invalid JSON line '{line}': {e}");
        })
    }

    fn request(&mut self, id: u64, method: &str, params: Value) -> Value {
        self.send_json(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }));
        let resp = self.recv_json();
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], id);
        resp
    }
}

impl Drop for McpTestClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn mcp_handshake_tools_list_and_all_five_tools() {
    let tmp = tempdir().expect("tempdir");

    // Create a drop-in PreCompact hook executable for inspect_hooks.
    let hook_dir = tmp.path().join("hooks.d").join("pre-compact");
    fs::create_dir_all(&hook_dir).expect("create hook dir");
    let hook_path = hook_dir.join("10-test-hook.sh");
    fs::write(&hook_path, "#!/bin/sh\ncat >/dev/null\necho '{}'\n").expect("write hook");
    #[cfg(unix)]
    {
        let mut perms = fs::metadata(&hook_path).expect("metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&hook_path, perms).expect("chmod");
    }

    // Create a SKILL.md for rehydrate_skills.
    let skills_root = tmp.path().join("skills");
    let sample_skill_dir = skills_root.join("alpha-skill");
    fs::create_dir_all(&sample_skill_dir).expect("create skill dir");
    let skill_md = sample_skill_dir.join("SKILL.md");
    fs::write(&skill_md, "# Alpha Skill\nFollow alpha steps carefully.\n").expect("write skill");

    let hooks_arg = tmp.path().to_str().expect("utf8 hooks path");
    let skills_arg = skills_root.to_str().expect("utf8 skills path");

    let mut client = McpTestClient::spawn(&[
        "--default-profile",
        "inbox",
        "--budget-tier",
        "small",
        "--hooks-dir",
        hooks_arg,
        "--skills-dir",
        skills_arg,
    ]);

    // 1. initialize -> notifications/initialized -> ping
    let init = client.request(
        1,
        "initialize",
        json!({ "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": { "name": "test", "version": "1.0" } }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(init["result"]["capabilities"]["tools"], json!({}));
    assert_eq!(init["result"]["serverInfo"]["name"], "agent-compaction");
    assert_eq!(
        init["result"]["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION")
    );

    // Notification produces no stdout frame.
    client.send_json(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }));
    // Empty line is ignored cleanly.
    client.send_line("   ");

    let ping = client.request(2, "ping", json!({}));
    assert_eq!(ping["result"], json!({}));

    // 2. tools/list verifies all 5 tools and Draft 2020-12 inputSchema.
    let list = client.request(3, "tools/list", json!({}));
    let tools = list["result"]["tools"].as_array().expect("tools array");
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    assert_eq!(
        names,
        vec![
            "compact_messages",
            "supersede_live_state",
            "list_profiles",
            "inspect_hooks",
            "rehydrate_skills",
        ]
    );
    for tool in tools {
        assert_eq!(
            tool["inputSchema"]["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
        assert_eq!(tool["inputSchema"]["type"], "object");
    }

    // 3. list_profiles
    let profiles_resp = client.request(
        4,
        "tools/call",
        json!({ "name": "list_profiles", "arguments": {} }),
    );
    assert_eq!(profiles_resp["result"]["isError"], false);
    let profiles_sc = &profiles_resp["result"]["structuredContent"];
    assert_eq!(profiles_sc["default_profile"], "inbox");
    assert_eq!(profiles_sc["default_budget_tier"], "small");
    assert_eq!(profiles_sc["profiles"].as_array().unwrap().len(), 3);
    assert_eq!(profiles_sc["budget_tiers"].as_array().unwrap().len(), 3);
    // Verify text content mirrors structuredContent JSON.
    let text_payload: Value = serde_json::from_str(
        profiles_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .expect("content text is valid JSON");
    assert_eq!(&text_payload, profiles_sc);

    // 4. supersede_live_state
    let supersede_resp = client.request(
        5,
        "tools/call",
        json!({
            "name": "supersede_live_state",
            "arguments": {
                "messages": [
                    { "role": "assistant", "state_key": "board:status", "content": "Progress 20%" },
                    { "role": "user", "content": "Keep going" },
                    { "role": "assistant", "state_key": "board:status", "content": "Progress 90%" }
                ]
            }
        }),
    );
    assert_eq!(supersede_resp["result"]["isError"], false);
    let sup_sc = &supersede_resp["result"]["structuredContent"];
    assert_eq!(sup_sc["messages"].as_array().unwrap().len(), 2);
    assert_eq!(sup_sc["superseded"].as_array().unwrap().len(), 1);
    assert_eq!(sup_sc["live_state"][0]["state_key"], "board:status");
    assert_eq!(sup_sc["live_state"][0]["content"], "Progress 90%");

    // 5. compact_messages with inbox profile and keyed live-state blocks
    let compact_resp = client.request(
        6,
        "tools/call",
        json!({
            "name": "compact_messages",
            "arguments": {
                "profile": "inbox",
                "level": "l3",
                "provider": "anthropic",
                "supersede_live_state": true,
                "discover_hooks": false,
                "messages": [
                    { "role": "assistant", "metadata": { "state_key": "deploy:state" }, "content": "Pending" },
                    { "role": "assistant", "content": "<!-- state_key: deploy:state -->\nDeployed v2" },
                    { "role": "user", "content": "Summarize current state." }
                ]
            }
        }),
    );
    assert_eq!(compact_resp["result"]["isError"], false);
    let cmp_sc = &compact_resp["result"]["structuredContent"];
    assert_eq!(cmp_sc["outcome"], "applied");
    assert_eq!(cmp_sc["superseded_records"].as_array().unwrap().len(), 1);
    assert_eq!(cmp_sc["live_state_entries"][0]["state_key"], "deploy:state");
    assert!(cmp_sc["tokens_before"].as_u64().unwrap() > 0);
    assert!(cmp_sc["tokens_after"].as_u64().unwrap() > 0);

    // 6. inspect_hooks
    let hooks_resp = client.request(
        7,
        "tools/call",
        json!({ "name": "inspect_hooks", "arguments": {} }),
    );
    assert_eq!(hooks_resp["result"]["isError"], false);
    let hooks_sc = &hooks_resp["result"]["structuredContent"];
    assert_eq!(hooks_sc["schema_version"], 1);
    assert_eq!(
        hooks_sc["schemas"]["hook_contract"],
        "schemas/hook-contract-v1.schema.json"
    );
    assert_eq!(
        hooks_sc["schemas"]["mcp_tools"],
        "schemas/mcp-tools.schema.json"
    );
    assert_eq!(hooks_sc["pre_compact"].as_array().unwrap().len(), 1);
    assert_eq!(hooks_sc["pre_compact"][0]["name"], "10-test-hook.sh");

    // 7. rehydrate_skills
    let rehydrate_resp = client.request(
        8,
        "tools/call",
        json!({
            "name": "rehydrate_skills",
            "arguments": {
                "budget_tokens": 2000,
                "state_context": { "task": "v2-mcp" }
            }
        }),
    );
    assert_eq!(rehydrate_resp["result"]["isError"], false);
    let reh_sc = &rehydrate_resp["result"]["structuredContent"];
    assert_eq!(reh_sc["discovered_count"], 1);
    assert_eq!(reh_sc["reload_skills"][0]["name"], "alpha-skill");
    let blocks = reh_sc["rehydrate_blocks"].as_array().unwrap();
    assert!(blocks.len() >= 2);
    assert!(blocks.iter().any(|b| b["id"] == "state-context"));
    assert!(blocks.iter().any(|b| {
        b["id"] == "reload-skill:alpha-skill"
            && b["text"]
                .as_str()
                .unwrap()
                .contains("Follow alpha steps carefully.")
    }));
}

#[test]
fn mcp_error_handling_covers_parse_method_params_and_tool_errors() {
    let mut client = McpTestClient::spawn(&[]);

    // Parse error (-32700)
    client.send_line("{bad json");
    let parse_err = client.recv_json();
    assert_eq!(parse_err["error"]["code"], -32700);

    // Invalid request (-32600)
    client.send_json(&json!({ "id": 10, "method": "ping" }));
    let invalid_req = client.recv_json();
    assert_eq!(invalid_req["id"], 10);
    assert_eq!(invalid_req["error"]["code"], -32600);

    // Method not found (-32601)
    let unknown_method = client.request(11, "unknown/method", json!({}));
    assert_eq!(unknown_method["error"]["code"], -32601);

    // Invalid params (-32602): missing tool name
    let missing_name = client.request(12, "tools/call", json!({ "arguments": {} }));
    assert_eq!(missing_name["error"]["code"], -32602);

    // Invalid params (-32602): arguments not an object
    let bad_args_type = client.request(
        13,
        "tools/call",
        json!({ "name": "list_profiles", "arguments": "not-an-object" }),
    );
    assert_eq!(bad_args_type["error"]["code"], -32602);

    // Unknown tool -> isError: true
    let unknown_tool = client.request(
        14,
        "tools/call",
        json!({ "name": "does_not_exist", "arguments": {} }),
    );
    assert_eq!(unknown_tool["result"]["isError"], true);

    // Tool input validation error -> isError: true
    let bad_compact = client.request(
        15,
        "tools/call",
        json!({
            "name": "compact_messages",
            "arguments": { "messages": [], "profile": "nonexistent" }
        }),
    );
    assert_eq!(bad_compact["result"]["isError"], true);
}
