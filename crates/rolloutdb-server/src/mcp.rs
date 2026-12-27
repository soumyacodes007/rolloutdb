//! Built-In Model Context Protocol (MCP) JSON-RPC 2.0 Server.
//! Supports both Streamable HTTP (`POST /mcp`) and stdio (`rolloutdb mcp`).
//!
//! Exposes 11 trajectory forensics & RL tools:
//! `stats`, `sql`, `search`, `seq_match`, `analyze_cache`, `diff_trajectories`,
//! `diverge`, `top_errors`, `show_trace`, `fork_trace`, `export_rl_batch`.

use crate::AppState;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bytes::Bytes;
use rolloutdb_core::{RlExportOptions, RolloutError, RolloutStore};
use serde_json::{json, Value};
use std::io::{BufRead, ErrorKind, Write};
use std::sync::Arc;

pub fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "stats",
            "description": "Get RolloutDB storage telemetry, Merkle prefix deduplication ratio, compression savings, latency P50/P95, and fleet cache health.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "sql",
            "description": "Execute a safe read-only SQL or ATQL query (SELECT/WITH/EXPLAIN, WHERE TRAJECTORY '...', SEQ_MATCH, ANALYZE CACHE, DIFF, DIVERGE, TOP ERRORS, FORK, MINE DPO PAIRS).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Read-only SQL or ATQL statement" },
                    "max_rows": { "type": "integer", "description": "Optional max rows (default 200)" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "search",
            "description": "Full-text BM25 search across agent step inputs, outputs, tool names, and error messages.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "hybrid_search",
            "description": "Hybrid BM25 + quantized semantic vector search fused with Reciprocal Rank Fusion (RRF, k=60) — finds paraphrased failure modes even with zero exact lexical overlap.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "seq_match",
            "description": "Find trajectories matching a structural sequence pattern like 'LLM -> TOOL(bash, ERROR) >> TOOL(bash, ERROR)'.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pattern": { "type": "string" },
                    "limit": { "type": "integer" }
                },
                "required": ["pattern"]
            }
        },
        {
            "name": "analyze_cache",
            "description": "Run Merkle-DAG KV prompt cache-bust forensics on a run to pinpoint exact divergence turn, root cause, wasted tokens, and wasted USD.",
            "inputSchema": {
                "type": "object",
                "properties": { "run_id": { "type": "string" } },
                "required": ["run_id"]
            }
        },
        {
            "name": "diff_trajectories",
            "description": "Compute step-by-step LCS alignment diff between two runs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_a": { "type": "string" },
                    "run_b": { "type": "string" }
                },
                "required": ["run_a", "run_b"]
            }
        },
        {
            "name": "diverge",
            "description": "Pinpoint the exact first step where a failing trajectory diverged from a passing trajectory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pass_run_id": { "type": "string" },
                    "fail_run_id": { "type": "string" }
                },
                "required": ["pass_run_id", "fail_run_id"]
            }
        },
        {
            "name": "top_errors",
            "description": "Cluster and rank failing tool errors across runs by failure rate and occurrence count.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dataset": { "type": "string" },
                    "task_id": { "type": "string" },
                    "limit": { "type": "integer" }
                }
            }
        },
        {
            "name": "show_trace",
            "description": "Inspect the full run metadata, step call tree, evals, and reconstructed messages for a run_id.",
            "inputSchema": {
                "type": "object",
                "properties": { "run_id": { "type": "string" } },
                "required": ["run_id"]
            }
        },
        {
            "name": "fork_trace",
            "description": "Create a zero-copy CoW branch of a run at step k, returning reconstructed prompt messages and tool playback cassettes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": { "type": "string" },
                    "at_step": { "type": "integer" }
                },
                "required": ["run_id", "at_step"]
            }
        },
        {
            "name": "export_rl_batch",
            "description": "Preview a packed GRPO/RLVR training batch with exact token_ids, logprobs, loss_mask, and optional nonzero-variance group filtering (defaults: nonzero_variance_only=false, limit_runs=500).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project": { "type": "string" },
                    "dataset": { "type": "string" },
                    "min_reward": { "type": "number" },
                    "nonzero_variance_only": { "type": "boolean" },
                    "require_token_ids": { "type": "boolean" },
                    "limit_runs": { "type": "integer" }
                }
            }
        }
    ])
}

const KNOWN_TOOLS: &[&str] = &[
    "stats",
    "sql",
    "search",
    "hybrid_search",
    "seq_match",
    "analyze_cache",
    "diff_trajectories",
    "diverge",
    "top_errors",
    "show_trace",
    "fork_trace",
    "export_rl_batch",
];

fn rpc_error(id: Value, code: i64, msg: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": msg.into() }
    })
}

fn is_valid_rpc_id(v: &Value) -> bool {
    matches!(v, Value::String(_) | Value::Number(_) | Value::Null)
}

pub fn handle_mcp_request(store: &RolloutStore, req: &Value) -> Option<Value> {
    let Some(obj) = req.as_object() else {
        return Some(rpc_error(Value::Null, -32600, "Invalid Request: expected JSON object"));
    };

    if obj.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") {
        return Some(rpc_error(
            Value::Null,
            -32600,
            "Invalid Request: 'jsonrpc' must be '2.0'",
        ));
    }

    let id_opt = obj.get("id");
    if let Some(id_v) = id_opt {
        if !is_valid_rpc_id(id_v) {
            return Some(rpc_error(
                Value::Null,
                -32600,
                "Invalid Request: 'id' must be string, number, or null",
            ));
        }
    }

    let Some(method) = obj
        .get("method")
        .and_then(|v| v.as_str())
        .filter(|m| !m.is_empty())
    else {
        return Some(rpc_error(
            id_opt.cloned().unwrap_or(Value::Null),
            -32600,
            "Invalid Request: missing non-empty string 'method'",
        ));
    };

    // Valid JSON-RPC notification (no `id`): no response emitted
    if id_opt.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id_val = id_opt.unwrap().clone();

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": {
                    "name": "rolloutdb",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })),
        "ping" => Some(json!({ "jsonrpc": "2.0", "id": id_val, "result": {} })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "result": { "tools": mcp_tools_schema() }
        })),
        "tools/call" => {
            let Some(params) = obj.get("params").and_then(|v| v.as_object()) else {
                return Some(rpc_error(
                    id_val,
                    -32602,
                    "Invalid params: 'params' must be a JSON object",
                ));
            };
            let Some(tool_name) = params
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            else {
                return Some(rpc_error(
                    id_val,
                    -32602,
                    "Invalid params: missing tool 'name'",
                ));
            };
            if !KNOWN_TOOLS.contains(&tool_name) {
                return Some(rpc_error(
                    id_val,
                    -32602,
                    format!("Invalid params: unknown tool '{tool_name}'"),
                ));
            }
            let args = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(v) if v.is_object() => v.clone(),
                Some(_) => {
                    return Some(rpc_error(
                        id_val,
                        -32602,
                        "Invalid params: 'arguments' must be an object",
                    ));
                }
            };

            match dispatch_tool(store, tool_name, &args) {
                Ok(val) => {
                    let pretty = serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".into());
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id_val,
                        "result": {
                            "content": [{ "type": "text", "text": pretty }],
                            "isError": false
                        }
                    }))
                }
                Err(e) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "content": [{ "type": "text", "text": format!("Error: {e}") }],
                        "isError": true
                    }
                })),
            }
        }
        _ => Some(rpc_error(
            id_val,
            -32601,
            format!("Method not found: {method}"),
        )),
    }
}

fn req_str<'a>(args: &'a Value, key: &str) -> rolloutdb_core::Result<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| RolloutError::InvalidInput(format!("missing required string '{key}'")))
}

fn opt_nonempty_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn opt_u32_clamped(args: &Value, key: &str, default: u32, max: u32) -> rolloutdb_core::Result<u32> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| RolloutError::InvalidInput(format!("'{key}' must be a non-negative integer")))?;
            Ok(u32::try_from(n).unwrap_or(max).clamp(1, max))
        }
    }
}

fn dispatch_tool(store: &RolloutStore, name: &str, args: &Value) -> rolloutdb_core::Result<Value> {
    match name {
        "stats" => Ok(json!({
            "storage": store.storage_stats()?,
            "cache": store.fleet_cache_summary(200)?,
        })),
        "sql" => {
            let q = req_str(args, "query")?;
            let max_rows = match args.get("max_rows") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let n = v.as_u64().ok_or_else(|| {
                        RolloutError::InvalidInput("'max_rows' must be a positive integer".into())
                    })?;
                    Some(usize::try_from(n).unwrap_or(5000))
                }
            };
            Ok(serde_json::to_value(store.execute_atql(q, max_rows)?)?)
        }
        "search" => {
            let q = req_str(args, "query")?;
            let lim = opt_u32_clamped(args, "limit", 25, 500)?;
            Ok(serde_json::to_value(store.search_steps_fts(q, lim)?)?)
        }
        "hybrid_search" => {
            let q = req_str(args, "query")?;
            let lim = opt_u32_clamped(args, "limit", 25, 200)?;
            Ok(serde_json::to_value(store.hybrid_search(q, lim, None, None)?)?)
        }
        "seq_match" => {
            let pat = req_str(args, "pattern")?;
            let lim = opt_u32_clamped(args, "limit", 50, 500)?;
            Ok(serde_json::to_value(store.seq_match(pat, lim)?)?)
        }
        "analyze_cache" => {
            let rid = req_str(args, "run_id")?;
            Ok(serde_json::to_value(store.analyze_cache(rid)?)?)
        }
        "diff_trajectories" => {
            let a = req_str(args, "run_a")?;
            let b = req_str(args, "run_b")?;
            Ok(serde_json::to_value(store.diff_trajectories(a, b)?)?)
        }
        "diverge" => {
            let a = req_str(args, "pass_run_id")?;
            let b = req_str(args, "fail_run_id")?;
            Ok(serde_json::to_value(store.diverge(a, b)?)?)
        }
        "top_errors" => {
            let ds = opt_nonempty_str(args, "dataset");
            let tid = opt_nonempty_str(args, "task_id");
            let lim = opt_u32_clamped(args, "limit", 25, 200)?;
            Ok(serde_json::to_value(store.top_errors(ds, tid, lim)?)?)
        }
        "show_trace" => {
            let rid = req_str(args, "run_id")?;
            Ok(serde_json::to_value(store.get_run_detail(rid)?)?)
        }
        "fork_trace" => {
            let rid = req_str(args, "run_id")?;
            let raw_step = args
                .get("at_step")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| RolloutError::InvalidInput("missing non-negative integer 'at_step'".into()))?;
            let at_step = u32::try_from(raw_step)
                .map_err(|_| RolloutError::InvalidInput(format!("'at_step' {raw_step} exceeds u32::MAX")))?;
            Ok(serde_json::to_value(store.fork_run(rid, at_step, None)?)?)
        }
        "export_rl_batch" => {
            let lim = opt_u32_clamped(args, "limit_runs", 500, 5000)?;
            let opts = RlExportOptions {
                project: opt_nonempty_str(args, "project").map(str::to_string),
                dataset: opt_nonempty_str(args, "dataset").map(str::to_string),
                min_reward: args.get("min_reward").and_then(|v| v.as_f64()),
                nonzero_variance_only: args
                    .get("nonzero_variance_only")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                require_token_ids: args
                    .get("require_token_ids")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                limit_runs: Some(lim),
            };
            let summary = store.build_grpo_dataset(&opts)?;
            Ok(json!({
                "total_candidate_runs": summary.total_candidate_runs,
                "exported_records": summary.exported_records,
                "kept_groups": summary.kept_groups,
                "dropped_zero_variance_groups": summary.dropped_zero_variance_groups,
                "exact_token_id_coverage": summary.exact_token_id_coverage,
                "total_tokens_exported": summary.total_tokens_exported,
                "truncated": summary.truncated,
                "sample_records": summary.records.iter().take(5).collect::<Vec<_>>(),
            }))
        }
        other => Err(RolloutError::InvalidInput(format!("unknown MCP tool '{other}'"))),
    }
}

pub async fn mcp_http_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::OK,
                Json(rpc_error(Value::Null, -32700, format!("Parse error: {e}"))),
            )
                .into_response();
        }
    };

    let is_fork_call = req.get("method").and_then(|v| v.as_str()) == Some("tools/call")
        && req.pointer("/params/name").and_then(|v| v.as_str()) == Some("fork_trace");

    let store = state.store.clone();
    let res = tokio::task::spawn_blocking(move || handle_mcp_request(&store, &req)).await;
    match res {
        Ok(Some(val)) => {
            if is_fork_call && val.pointer("/result/isError") == Some(&json!(false)) {
                state.emit("run_forked", "mcp", "Created CoW fork via MCP tool");
            }
            (StatusCode::OK, Json(val)).into_response()
        }
        Ok(None) => StatusCode::ACCEPTED.into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(rpc_error(Value::Null, -32603, format!("Internal error: {e}"))),
        )
            .into_response(),
    }
}

fn write_stdio_line(stdout: &mut std::io::Stdout, val: &Value) -> std::io::Result<bool> {
    match writeln!(stdout, "{val}").and_then(|_| stdout.flush()) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(false),
        Err(e) => Err(e),
    }
}

/// Run MCP JSON-RPC 2.0 over newline-delimited stdin/stdout (`rolloutdb mcp`).
pub fn run_mcp_stdio(store: Arc<RolloutStore>) -> anyhow::Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = rpc_error(Value::Null, -32700, format!("Parse error: {e}"));
                if !write_stdio_line(&mut stdout, &err)? {
                    return Ok(());
                }
                continue;
            }
        };
        if let Some(resp) = handle_mcp_request(&store, &req) {
            if !write_stdio_line(&mut stdout, &resp)? {
                return Ok(());
            }
        }
    }
    Ok(())
}
