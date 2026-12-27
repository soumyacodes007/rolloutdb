//! Realistic multi-turn AI agent trajectory seeder (`rolloutdb seed` / `rolloutdb serve --seed`).
//!
//! Seeds 10 rich trajectories (9 SWE-bench runs + 1 zero-copy CoW fork) featuring:
//! - Deep 10–14 step hierarchical call trees (`AGENT` -> `LLM` -> `TOOL`)
//! - Shared system prompts & tool schemas (demonstrating >6x Merkle prefix dedup)
//! - Real prompt cache busts (`timestamp_injected`, `tool_schema_reordered`, `system_prompt_changed`, `history_mutated`)
//! - Paired passing vs failing trajectories for `DIFF`, `DIVERGE`, `TOP ERRORS`, `GRPO`, and `MINE DPO PAIRS`
//! - Exact sampled `token_ids`, `logprobs`, and `loss_mask` tensors
//! - A real zero-copy CoW fork showing lineage

use chrono::{Duration, Utc};
use rolloutdb_core::{
    IngestRunRequest, Message, RolloutStore, RunStatus, StepInput, StepKind, ToolCall,
};
use rolloutdb_redact::RedactMode;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn msg(role: &str, content: &str) -> Message {
    Message {
        role: role.into(),
        content: content.into(),
        name: None,
        tool_call_id: None,
        tool_calls: vec![],
    }
}

fn synth_tokens(seed: u32, len: usize) -> (Vec<u32>, Vec<f32>, Vec<bool>) {
    let mut tids = Vec::with_capacity(len);
    let mut lps = Vec::with_capacity(len);
    let mut mask = Vec::with_capacity(len);
    let prompt_cut = len / 3;
    for i in 0..len {
        tids.push(1000 + ((seed.wrapping_mul(31) + (i as u32) * 17) % 120_000));
        lps.push(-0.04 - ((i % 9) as f32) * 0.11);
        mask.push(i >= prompt_cut);
    }
    (tids, lps, mask)
}

fn swe_tools_ordered() -> Value {
    json!([
        {"name": "read_file", "description": "Read a repository file by path and line range"},
        {"name": "grep_search", "description": "Search codebase with ripgrep regex"},
        {"name": "edit_file", "description": "Apply targeted search-and-replace patch"},
        {"name": "bash", "description": "Run shell command inside sandbox container"},
        {"name": "pytest", "description": "Execute pytest suite and capture traceback"}
    ])
}

fn swe_tools_reordered() -> Value {
    json!([
        {"name": "pytest", "description": "Execute pytest suite and capture traceback"},
        {"name": "bash", "description": "Run shell command inside sandbox container"},
        {"name": "edit_file", "description": "Apply targeted search-and-replace patch"},
        {"name": "grep_search", "description": "Search codebase with ripgrep regex"},
        {"name": "read_file", "description": "Read a repository file by path and line range"}
    ])
}

#[derive(Clone, Copy)]
enum BustScenario {
    Clean,
    TimestampInjected,
    ToolSchemaReordered,
    SystemPromptChanged,
    HistoryMutated,
}

fn build_swe_trajectory(
    run_id: &str,
    task_id: &str,
    name: &str,
    model: &str,
    passed: bool,
    bust: BustScenario,
    offset_mins: i64,
) -> IngestRunRequest {
    let t0 = Utc::now() - Duration::minutes(offset_mins);
    let base_sys = "\
You are RolloutCoder, an autonomous software engineering agent operating inside an isolated repository sandbox.\n\n\
Operating Guidelines:\n\
1. Reproduce the failing behavior first by inspecting the relevant test module and running `pytest`.\n\
2. Trace the root cause across call sites before editing code; prefer minimal, surgical patches that preserve backward compatibility.\n\
3. Keep tool invocations deterministic and avoid injecting volatile timestamps or reordering tool schemas across turns so provider KV prompt caches stay warm.\n\
4. Verify every change against the full targeted test suite and summarize the root cause, modified files, and final test status clearly.\n\n\
Sandbox Rules:\n\
- Never hardcode API keys, tokens, or credentials in code, tests, or logs.\n\
- Do not silence exceptions or skip failing assertions to force a green run.\n\
- Inspect stderr and exit codes explicitly on every shell command before retrying.";
    let tools_std = swe_tools_ordered();

    let root_span = format!("sp_{run_id}_root");
    let mut steps = vec![StepInput {
        span_id: Some(root_span.clone()),
        parent_span_id: None,
        step_index: 0,
        kind: StepKind::Agent,
        name: format!("SWEAgent::{task_id}"),
        status: if passed { RunStatus::Ok } else { RunStatus::Error },
        model: Some(model.into()),
        tool_name: None,
        input_messages: vec![],
        tools_schema: None,
        input_text: Some(format!("Resolve issue {task_id} and verify pytest passes.")),
        output_text: Some(if passed {
            format!("Resolved {task_id}: all regression tests green.")
        } else {
            format!("Failed {task_id}: exceeded retry budget after tool errors.")
        }),
        tool_calls: vec![],
        error_message: if passed {
            None
        } else {
            Some("MaxRetriesExceeded: test suite still failing after 3 attempts".into())
        },
        input_tokens: 0,
        output_tokens: 0,
        cached_tokens: 0,
        cost_usd: 0.0,
        duration_ms: 420,
        started_at: Some(t0),
        token_ids: None,
        logprobs: None,
        loss_mask: None,
        metadata: BTreeMap::new(),
    }];

    let mut history = vec![
        msg("system", &base_sys),
        msg(
            "user",
            &format!("Fix failing behavior in {task_id}. Inspect files, apply patch, and run pytest."),
        ),
    ];

    let tool_plan: Vec<(&str, &str, &str, bool)> = if passed {
        vec![
            ("grep_search", "query='def parse_query_params'", "src/http/params.py:42: def parse_query_params(raw):", false),
            ("read_file", "path='src/http/params.py', lines='30-85'", "def parse_query_params(raw):\n  return dict(p.split('=') for p in raw.split('&'))", false),
            ("pytest", "tests/test_params.py -q", "FAILED test_empty_value - ValueError: dictionary update sequence element #0 has length 1", true),
            ("edit_file", "path='src/http/params.py', fix empty value split", "Applied 4-line patch cleanly.", false),
            ("pytest", "tests/test_params.py -q", "18 passed in 0.42s", false),
        ]
    } else {
        vec![
            ("grep_search", "query='def parse_query_params'", "src/http/params.py:42: def parse_query_params(raw):", false),
            ("bash", "python -m pytest tests/test_params.py", "ConnectionRefusedError: [Errno 111] Connection refused to redis:6379", true),
            ("bash", "python -m pytest tests/test_params.py --retry", "ConnectionRefusedError: [Errno 111] Connection refused to redis:6379", true),
            ("bash", "python -m pytest tests/test_params.py --no-cache", "ConnectionRefusedError: [Errno 111] Connection refused to redis:6379", true),
            ("edit_file", "path='src/http/params.py', blind patch", "SyntaxError: invalid syntax at line 49", true),
        ]
    };

    let mut step_idx = 1u32;
    for (turn, (tool, arg, tool_out, is_err)) in tool_plan.into_iter().enumerate() {
        let mut turn_messages = history.clone();
        let mut turn_tools = tools_std.clone();
        let mut cached_tok = if turn == 0 { 0 } else { 2800 + (turn as u32) * 320 };

        // Inject deliberate realistic prompt cache bust on turn 2+
        if turn >= 2 {
            match bust {
                BustScenario::Clean => {}
                BustScenario::TimestampInjected => {
                    turn_messages[0].content = format!(
                        "{base_sys} Current time: 2026-12-27T12:0{turn}:15Z"
                    );
                    cached_tok = 0;
                }
                BustScenario::ToolSchemaReordered => {
                    if turn % 2 == 0 {
                        turn_tools = swe_tools_reordered();
                    }
                    cached_tok = 0;
                }
                BustScenario::SystemPromptChanged => {
                    if turn == 2 {
                        turn_messages[0].content = format!(
                            "{base_sys} [RETRY MODE ENABLED: focus exclusively on root cause]"
                        );
                        cached_tok = 0;
                    }
                }
                BustScenario::HistoryMutated => {
                    turn_messages[1].content = format!(
                        "[SUMMARIZED USER PROMPT turn={turn}] Fix {task_id} quickly."
                    );
                    cached_tok = 900;
                }
            }
        }

        let in_tok = 3200 + (turn as u32) * 410;
        let out_tok = 160 + (turn as u32) * 25;
        let cost = ((in_tok.saturating_sub(cached_tok)) as f64 * 3.0
            + cached_tok as f64 * 0.30
            + out_tok as f64 * 15.0)
            / 1_000_000.0;
        let (tids, lps, mask) = synth_tokens(step_idx + (offset_mins as u32), 24);
        let llm_span = format!("sp_{run_id}_llm_{turn}");

        steps.push(StepInput {
            span_id: Some(llm_span.clone()),
            parent_span_id: Some(root_span.clone()),
            step_index: step_idx,
            kind: StepKind::Llm,
            name: format!("llm.turn_{turn}"),
            status: RunStatus::Ok,
            model: Some(model.into()),
            tool_name: None,
            input_messages: turn_messages,
            tools_schema: Some(turn_tools),
            input_text: None,
            output_text: Some(format!("Calling `{tool}` to inspect/verify step {turn}.")),
            tool_calls: vec![ToolCall {
                id: format!("tc_{turn}"),
                name: tool.into(),
                arguments: json!({ "input": arg }),
            }],
            error_message: None,
            input_tokens: in_tok,
            output_tokens: out_tok,
            cached_tokens: cached_tok,
            cost_usd: cost,
            duration_ms: 820 + (turn as u64) * 140,
            started_at: Some(t0 + Duration::seconds((step_idx as i64) * 2)),
            token_ids: Some(tids),
            logprobs: Some(lps),
            loss_mask: Some(mask),
            metadata: BTreeMap::new(),
        });
        step_idx += 1;

        steps.push(StepInput {
            span_id: Some(format!("sp_{run_id}_tool_{turn}")),
            parent_span_id: Some(llm_span),
            step_index: step_idx,
            kind: StepKind::Tool,
            name: tool.into(),
            status: if is_err { RunStatus::Error } else { RunStatus::Ok },
            model: None,
            tool_name: Some(tool.into()),
            input_messages: vec![],
            tools_schema: None,
            input_text: Some(arg.into()),
            output_text: Some(tool_out.into()),
            tool_calls: vec![],
            error_message: if is_err { Some(tool_out.into()) } else { None },
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: 0,
            cost_usd: 0.0,
            duration_ms: 190 + (turn as u64) * 75,
            started_at: Some(t0 + Duration::seconds((step_idx as i64) * 2)),
            token_ids: None,
            logprobs: None,
            loss_mask: None,
            metadata: BTreeMap::new(),
        });
        step_idx += 1;

        history.push(msg("assistant", &format!("Calling `{tool}` ({arg})")));
        history.push(msg("tool", tool_out));
    }

    let mut tags = BTreeMap::new();
    tags.insert("env".into(), "docker-sandbox".into());
    tags.insert("suite".into(), "swe-bench-lite".into());

    IngestRunRequest {
        run_id: Some(run_id.into()),
        project: "swe-agent".into(),
        dataset: Some("swe-bench-lite".into()),
        task_id: Some(task_id.into()),
        name: Some(name.into()),
        model: Some(model.into()),
        status: Some(if passed { RunStatus::Ok } else { RunStatus::Error }),
        reward: Some(if passed { 1.0 } else { 0.0 }),
        parent_run_id: None,
        fork_step: None,
        tags,
        metadata: BTreeMap::new(),
        started_at: Some(t0),
        steps,
    }
}

/// Seed a rich set of realistic multi-turn trajectories, evals, and a CoW fork into `store`.
pub fn seed_demo_data(store: &RolloutStore) -> rolloutdb_core::Result<usize> {
    let runs = vec![
        // Task 1: django-14201 (Pass clean + Fail with TimestampInjected cache bust + Fail with ToolSchemaReordered)
        build_swe_trajectory(
            "run_django_pass_01",
            "django-14201",
            "django-14201 • clean pass",
            "claude-sonnet-4",
            true,
            BustScenario::Clean,
            45,
        ),
        build_swe_trajectory(
            "run_django_fail_02",
            "django-14201",
            "django-14201 • redis loop + timestamp bust",
            "claude-sonnet-4",
            false,
            BustScenario::TimestampInjected,
            40,
        ),
        build_swe_trajectory(
            "run_django_fail_03",
            "django-14201",
            "django-14201 • reordered tools bust",
            "gpt-4o",
            false,
            BustScenario::ToolSchemaReordered,
            35,
        ),
        // Task 2: fastapi-8812 (Pass clean + Fail with SystemPromptChanged)
        build_swe_trajectory(
            "run_fastapi_pass_01",
            "fastapi-8812",
            "fastapi-8812 • clean pass",
            "claude-sonnet-4",
            true,
            BustScenario::Clean,
            30,
        ),
        build_swe_trajectory(
            "run_fastapi_fail_02",
            "fastapi-8812",
            "fastapi-8812 • system prompt mutation",
            "qwen3-32b-rl",
            false,
            BustScenario::SystemPromptChanged,
            25,
        ),
        // Task 3: pytest-3390 (Pass + Pass -> zero-variance GRPO group example!)
        build_swe_trajectory(
            "run_pytest_pass_01",
            "pytest-3390",
            "pytest-3390 • clean pass A",
            "qwen3-32b-rl",
            true,
            BustScenario::Clean,
            20,
        ),
        build_swe_trajectory(
            "run_pytest_pass_02",
            "pytest-3390",
            "pytest-3390 • clean pass B",
            "qwen3-32b-rl",
            true,
            BustScenario::Clean,
            18,
        ),
        // Task 4: sql-optimizer-09 (Pass with HistoryMutated bust + Fail)
        build_swe_trajectory(
            "run_sql_pass_01",
            "sql-optimizer-09",
            "sql-optimizer-09 • history compaction bust",
            "deepseek-r1",
            true,
            BustScenario::HistoryMutated,
            12,
        ),
        build_swe_trajectory(
            "run_sql_fail_02",
            "sql-optimizer-09",
            "sql-optimizer-09 • retry loop fail",
            "deepseek-r1",
            false,
            BustScenario::TimestampInjected,
            8,
        ),
    ];

    let count = runs.len();
    store.ingest_runs_batch(runs)?;

    // Ingest 1 demo run through `RedactMode::Redact` so Redaction Audit shows scrubbed findings
    // (using AWS official documentation placeholder key — zero real secrets anywhere!)
    let mut red_run = build_swe_trajectory(
        "run_sec_redacted_01",
        "infra-secrets-04",
        "infra-secrets-04 • env leak auto-redacted",
        "gpt-4o",
        true,
        BustScenario::Clean,
        5,
    );
    if let Some(s) = red_run.steps.get_mut(2) {
        s.output_text = Some(
            "Loaded staging .env: AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE, OWNER_EMAIL=oncall@acme-staging.io"
                .into(),
        );
    }
    store.ingest_run_with_redact(red_run, RedactMode::Redact)?;

    // Attach verifier eval records
    store.add_eval(
        "run_django_pass_01",
        "swe_unit_tests",
        1.0,
        true,
        Some("18/18 tests passed, 0 regressions".into()),
    )?;
    store.add_eval(
        "run_django_fail_02",
        "swe_unit_tests",
        0.0,
        false,
        Some("Redis sandbox unreachable during pytest".into()),
    )?;
    store.add_eval(
        "run_fastapi_pass_01",
        "swe_unit_tests",
        1.0,
        true,
        Some("OpenAPI schema & param tests green".into()),
    )?;

    // Delete any prior seeded fork so `seed_demo_data` is 100% idempotent
    store.delete_run("fork_django_recovery_01")?;
    store.fork_run(
        "run_django_fail_02",
        4,
        Some("fork_django_recovery_01".into()),
    )?;

    Ok(count + 2)
}
