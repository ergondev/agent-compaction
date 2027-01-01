use agent_compaction::BudgetTier;
use agent_compaction::cli::{Cli, Commands, resolve_compact_target_tokens, resolve_proxy_budget};
use agent_compaction::pre_compact::{
    PreCompactJsonOutput, PreCompactOptions, PreCompactOutputFormat, run_pre_compact,
};
use agent_compaction::proxy::{
    DEFAULT_TARGET_TOKENS, DEFAULT_THRESHOLD_TOKENS, ProxyConfig, UpstreamUrl,
};
use clap::Parser;

#[test]
fn budget_tier_end_to_end_pre_compact_and_cli() {
    let dir = tempfile::tempdir().unwrap();
    let transcript = dir.path().join("session.json");
    let payload = serde_json::json!([
        {"role": "user", "content": "error: build failed in module alpha"},
        {"role": "assistant", "content": "fixed module alpha and ran tests"}
    ]);
    std::fs::write(&transcript, serde_json::to_string(&payload).unwrap()).unwrap();

    let discovery_cfg = agent_compaction::hooks::HookDiscoveryConfig::default();

    // Unset budget tier omits field from JSON output for backwards compatibility.
    let out_default = run_pre_compact(
        PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(transcript.clone()),
            session_id: Some("tier-default".to_owned()),
            ..Default::default()
        },
        &discovery_cfg,
        None,
    )
    .unwrap();
    let val_default: serde_json::Value = serde_json::from_str(&out_default).unwrap();
    assert!(val_default["meta"].get("budget_tier").is_none());

    // Explicit tier is recorded in JSON meta.
    let out_tier = run_pre_compact(
        PreCompactOptions {
            format: PreCompactOutputFormat::Json,
            transcript: Some(transcript),
            session_id: Some("tier-small".to_owned()),
            budget_tier: Some(BudgetTier::Small),
            ..Default::default()
        },
        &discovery_cfg,
        None,
    )
    .unwrap();
    let parsed_tier: PreCompactJsonOutput = serde_json::from_str(&out_tier).unwrap();
    assert_eq!(parsed_tier.meta.budget_tier, Some(BudgetTier::Small));

    // Verify CLI wiring for proxy with --budget-tier and window capping.
    let cli = Cli::try_parse_from([
        "agent-compaction",
        "proxy",
        "--upstream",
        "http://127.0.0.1:8080",
        "--budget-tier",
        "medium",
        "--model-context-window",
        "local-64k=65536",
    ])
    .unwrap();
    let Commands::Proxy(args) = cli.command else {
        panic!("expected proxy command");
    };
    let (threshold, target, th_exp, tg_exp) =
        resolve_proxy_budget(args.budget_tier, args.threshold_tokens, args.target_tokens);
    let mut cfg = ProxyConfig::new(
        args.listen,
        UpstreamUrl::parse(args.upstream.as_deref().unwrap()).unwrap(),
    );
    cfg.budget_tier = args.budget_tier;
    cfg.threshold_tokens = threshold;
    cfg.target_tokens = target;
    cfg.threshold_tokens_explicit = th_exp;
    cfg.target_tokens_explicit = tg_exp;

    assert_eq!(cfg.effective_limits_for_request(None), (200_000, 120_000));
    assert_eq!(
        cfg.effective_limits_for_request(Some(65_536)),
        (39_321, 26_214)
    );

    // Legacy defaults remain untouched when neither tier nor overrides are supplied.
    assert_eq!(
        resolve_proxy_budget(None, None, None),
        (
            DEFAULT_THRESHOLD_TOKENS,
            DEFAULT_TARGET_TOKENS,
            false,
            false
        )
    );
    assert_eq!(
        resolve_compact_target_tokens(None, None),
        DEFAULT_TARGET_TOKENS
    );
}
