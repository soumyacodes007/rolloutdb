use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::StreamExt;
use rolloutdb_core::RolloutStore;
use rolloutdb_server::seed::seed_demo_data;
use rolloutdb_server::{build_router, AppState};
use serde_json::{json, Value};
use std::sync::Arc;
use tempfile::tempdir;
use tokio::net::TcpListener;

async fn spawn_mock_upstream() -> String {
    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                if is_stream {
                    // Deliberately split a 4-byte UTF-8 emoji (🚀 = F0 9F 9A 80) across two TCP chunks!
                    let full = concat!(
                        "data: {\"id\":\"cmpl_1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello 🚀 \"},\"logprobs\":{\"content\":[{\"token\":\"Hello \",\"token_id\":9906,\"logprob\":-0.12}]}}]}\n\n",
                        "data: {\"id\":\"cmpl_1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world!\",\"tool_calls\":[{\"index\":0,\"id\":\"tc_stream\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}}]},\"logprobs\":{\"content\":[{\"token\":\"world!\",\"token_id\":1917,\"logprob\":-0.05}]}}]}\n\n",
                        "data: {\"id\":\"cmpl_1\",\"model\":\"gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\n",
                        "data: [DONE]\n\n"
                    )
                    .as_bytes()
                    .to_vec();
                    let rocket_pos = full.windows(4).position(|w| w == "🚀".as_bytes()).unwrap();
                    let chunk1 = Bytes::copy_from_slice(&full[..rocket_pos + 2]);
                    let chunk2 = Bytes::copy_from_slice(&full[rocket_pos + 2..]);
                    let stream = futures_util::stream::iter(vec![
                        Ok::<Bytes, std::io::Error>(chunk1),
                        Ok::<Bytes, std::io::Error>(chunk2),
                    ]);
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(stream))
                        .unwrap()
                } else {
                    Json(json!({
                        "id": "cmpl_sync",
                        "model": "gpt-4o",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "Patch applied cleanly." },
                            "token_ids": [42, 43, 44],
                            "logprobs": {
                                "content": [
                                    {"token": "Patch", "token_id": 42, "logprob": -0.1},
                                    {"token": " applied", "token_id": 43, "logprob": -0.2},
                                    {"token": ".", "token_id": 44, "logprob": -0.05}
                                ]
                            }
                        }],
                        "usage": {
                            "prompt_tokens": 500,
                            "completion_tokens": 3,
                            "prompt_tokens_details": { "cached_tokens": 400 }
                        }
                    }))
                    .into_response()
                }
            }),
        )
        .route(
            "/v1/messages",
            post(|Json(body): Json<Value>| async move {
                let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                if is_stream {
                    let sse = concat!(
                        "event: message_start\n",
                        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s1\",\"model\":\"claude-sonnet-4\",\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":900,\"cache_creation_input_tokens\":50,\"output_tokens\":1}}}\n\n",
                        "event: content_block_delta\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Streaming Claude \"}}\n\n",
                        "event: content_block_delta\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"reply!\"}}\n\n",
                        "event: content_block_start\n",
                        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_s1\",\"name\":\"grep\"}}\n\n",
                        "event: content_block_delta\n",
                        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":\\\"auth\\\"}\"}}\n\n",
                        "event: message_delta\n",
                        "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":27}}\n\n"
                    );
                    (
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        sse.to_string(),
                    )
                        .into_response()
                } else {
                    Json(json!({
                        "id": "msg_01",
                        "model": "claude-sonnet-4",
                        "content": [
                            { "type": "text", "text": "Checking repository files." },
                            { "type": "tool_use", "id": "tu_1", "name": "read_file", "input": { "path": "src/main.rs" } }
                        ],
                        "usage": {
                            "input_tokens": 200,
                            "cache_read_input_tokens": 1800,
                            "cache_creation_input_tokens": 100,
                            "output_tokens": 45
                        }
                    }))
                    .into_response()
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}/v1") // Also tests trailing `/v1` normalization!
}

#[tokio::test]
async fn end_to_end_rest_proxy_sse_mcp_and_exports() {
    let dir = tempdir().unwrap();
    let store = Arc::new(RolloutStore::open(dir.path().join("it.db")).unwrap());
    // Seed twice to verify idempotency
    seed_demo_data(&store).unwrap();
    seed_demo_data(&store).unwrap();

    let upstream = spawn_mock_upstream().await;
    let state = AppState::new(store.clone(), upstream.clone(), upstream);
    let app = build_router(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();

    // 1. Health, Embedded Studio UI, CORS preflight & Stats
    let ui_html = client
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(ui_html.contains("RolloutDB Studio"));

    let missing_api = client
        .get(format!("{base}/api/v1/does_not_exist"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_api.status(), reqwest::StatusCode::NOT_FOUND);

    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");

    let cors_pre = client
        .request(reqwest::Method::OPTIONS, format!("{base}/v1/messages"))
        .header("Origin", "http://localhost:5173")
        .header("Access-Control-Request-Method", "POST")
        .header("Access-Control-Request-Headers", "x-api-key, x-rolloutdb-run-id")
        .send()
        .await
        .unwrap();
    assert!(cors_pre.status().is_success());

    let stats: Value = client
        .get(format!("{base}/api/v1/stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stats["storage"]["total_runs"].as_u64().unwrap() >= 10);
    assert!(stats["storage"]["dedup_ratio"].as_f64().unwrap() > 2.5);
    assert!(stats["cache"]["runs_with_busts"].as_u64().unwrap() >= 4);

    // 2. Live SSE stream delivery upon POST /api/v1/ingest
    let sse_resp = client
        .get(format!("{base}/api/v1/stream"))
        .send()
        .await
        .unwrap();
    let mut sse_stream = sse_resp.bytes_stream();

    let ingest_resp = client
        .post(format!("{base}/api/v1/ingest"))
        .json(&json!({
            "run_id": "sse_live_run",
            "project": "live",
            "name": "live_agent",
            "steps": []
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ingest_resp.status(), reqwest::StatusCode::CREATED);

    let sse_chunk = tokio::time::timeout(std::time::Duration::from_secs(3), sse_stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let sse_text = String::from_utf8_lossy(&sse_chunk);
    assert!(sse_text.contains("sse_live_run"), "SSE payload: {sse_text}");

    // 3. REST CRUD: list, get, patch (empty=400, valid=200), append step, add eval, delete
    let runs_list: Value = client
        .get(format!("{base}/api/v1/runs?project=live"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(runs_list["count"], 1);

    assert_eq!(
        client
            .patch(format!("{base}/api/v1/runs/sse_live_run"))
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );
    assert_eq!(
        client
            .patch(format!("{base}/api/v1/runs/sse_live_run"))
            .json(&json!({ "reward": 0.85 }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );
    assert_eq!(
        client
            .post(format!("{base}/api/v1/runs/sse_live_run/steps"))
            .json(&json!({
                "project": "live",
                "step_index": 0,
                "kind": "TOOL",
                "name": "pytest",
                "tool_name": "pytest",
                "output_text": "unique_marker_xyz"
            }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::CREATED
    );
    assert_eq!(
        client
            .post(format!("{base}/api/v1/runs/sse_live_run/evals"))
            .json(&json!({ "name": "ci", "score": 1.0, "passed": true }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::CREATED
    );
    let fts: Value = client
        .get(format!("{base}/api/v1/search/fts?q=unique_marker_xyz"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fts["count"], 1);

    assert_eq!(
        client
            .delete(format!("{base}/api/v1/runs/sse_live_run"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );

    // 4. ATQL + SQL + Unsafe SQL rejection + Forensics endpoints
    assert_eq!(
        client
            .post(format!("{base}/api/v1/query"))
            .json(&json!({ "query": "DELETE FROM runs" }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::FORBIDDEN
    );

    let traj_q: Value = client
        .post(format!("{base}/api/v1/query"))
        .json(&json!({ "query": "SELECT run_id, status FROM runs WHERE TRAJECTORY 'TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)'" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(traj_q["row_count"].as_u64().unwrap() >= 2);

    let seq_res: Value = client
        .get(format!("{base}/api/v1/seq-match?pattern=LLM%20->%20TOOL(pytest)"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(seq_res["count"].as_u64().unwrap() >= 1);

    let diff_res: Value = client
        .get(format!(
            "{base}/api/v1/diff?run_a=run_django_pass_01&run_b=run_django_fail_02"
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(diff_res["rows"].as_array().unwrap().len() >= 5);

    let fork_res = client
        .post(format!("{base}/api/v1/runs/run_django_pass_01/fork"))
        .json(&json!({ "at_step": 2 }))
        .send()
        .await
        .unwrap();
    assert_eq!(fork_res.status(), reqwest::StatusCode::CREATED);

    // 5. Exports: bogus preview rejected (400), GRPO preview, Parquet runs
    assert_eq!(
        client
            .post(format!("{base}/api/v1/export"))
            .json(&json!({ "format": "bogus_fmt", "preview": true }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );
    let pq_bytes = client
        .post(format!("{base}/api/v1/export"))
        .json(&json!({ "format": "parquet_runs" }))
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(&pq_bytes[..4], b"PAR1");

    // 6. OpenAI Proxy: concurrent calls on same run_id + UTF-8 split-chunk SSE streaming!
    let mut futs = Vec::new();
    for i in 0..4 {
        let c = client.clone();
        let b = base.clone();
        futs.push(tokio::spawn(async move {
            let r = c
                .post(format!("{b}/v1/chat/completions"))
                .header("x-rolloutdb-run-id", "proxy_concurrent_run")
                .json(&json!({
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": format!("concurrent req {i}")}]
                }))
                .send()
                .await
                .unwrap();
            assert!(r.status().is_success());
        }));
    }
    for f in futs {
        f.await.unwrap();
    }
    let conc = store.get_run_detail("proxy_concurrent_run").unwrap();
    let idxs: Vec<u32> = conc.steps.iter().map(|s| s.step_index).collect();
    assert_eq!(idxs, vec![0, 1, 2, 3]);

    // Streaming OpenAI with split multi-byte UTF-8 🚀 emoji!
    let oai_sse_text = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-rolloutdb-run-id", "proxy_stream_utf8")
        .json(&json!({
            "model": "gpt-4o",
            "stream": true,
            "messages": [{"role": "user", "content": "Say hello"}]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(oai_sse_text.contains("Hello 🚀 "));
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let s_detail = store.get_run_detail("proxy_stream_utf8").unwrap();
    assert_eq!(
        s_detail.steps[0].output_text.as_deref(),
        Some("Hello 🚀 world!")
    );
    assert_eq!(s_detail.steps[0].token_ids, Some(vec![9906, 1917]));

    // 7. Anthropic Proxy: BOTH non-streaming (with cache_creation_input_tokens!) AND streaming SSE!
    let anth = client
        .post(format!("{base}/v1/messages"))
        .header("x-rolloutdb-run-id", "proxy_anth_sync")
        .json(&json!({
            "model": "claude-sonnet-4",
            "system": "You are Claude",
            "messages": [{"role": "user", "content": "Read main.rs"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(anth.status().is_success());
    let a_detail = store.get_run_detail("proxy_anth_sync").unwrap();
    assert_eq!(a_detail.steps[0].input_tokens, 2100); // 200 + 1800 + 100
    assert_eq!(a_detail.steps[0].cached_tokens, 1800);

    let anth_sse = client
        .post(format!("{base}/v1/messages"))
        .header("x-rolloutdb-run-id", "proxy_anth_stream")
        .json(&json!({
            "model": "claude-sonnet-4",
            "stream": true,
            "messages": [{"role": "user", "content": "Stream reply"}]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(anth_sse.contains("Streaming Claude "));
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let as_detail = store.get_run_detail("proxy_anth_stream").unwrap();
    assert_eq!(
        as_detail.steps[0].output_text.as_deref(),
        Some("Streaming Claude reply!")
    );
    assert_eq!(as_detail.steps[0].input_tokens, 1050); // 100 + 900 + 50
    assert_eq!(as_detail.steps[0].output_tokens, 27);
    assert_eq!(as_detail.steps[0].tool_calls.len(), 1);
    assert_eq!(as_detail.steps[0].tool_calls[0].name, "grep");

    // 8. MCP JSON-RPC 2.0 compliance (valid + parse error -32700 + invalid request -32600 + unknown tool -32602 + notification 202)
    let bad_json: Value = client
        .post(format!("{base}/mcp"))
        .body("{not json")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bad_json["error"]["code"], -32700);

    let bad_req: Value = client
        .post(format!("{base}/mcp"))
        .json(&json!({ "id": { "bad": true }, "method": "ping" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bad_req["error"]["code"], -32600);

    let unknown_tool: Value = client
        .post(format!("{base}/mcp"))
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": { "name": "nonexistent_tool", "arguments": {} }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unknown_tool["error"]["code"], -32602);

    let notif = client
        .post(format!("{base}/mcp"))
        .json(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
        .send()
        .await
        .unwrap();
    assert_eq!(notif.status(), reqwest::StatusCode::ACCEPTED);

    let mcp_fork: Value = client
        .post(format!("{base}/mcp"))
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": { "name": "fork_trace", "arguments": { "run_id": "run_django_pass_01", "at_step": 1 } }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_fork["result"]["isError"], false);

    // 9. On-Ingest Secret & PII Redactor via HTTP header + Audit endpoint
    let fake_key = "AKIAIOSFODNN7EXAMPLE";
    let red_ingest = client
        .post(format!("{base}/api/v1/ingest"))
        .header("x-rolloutdb-redact", "redact")
        .json(&json!({
            "run_id": "run_http_redact",
            "project": "sec",
            "name": "secret_test",
            "steps": [{
                "step_index": 0,
                "kind": "TOOL",
                "name": "env_dump",
                "output_text": format!("Exported {fake_key} for alice@example.org")
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(red_ingest.status(), reqwest::StatusCode::CREATED);
    let scrubbed = store.get_run_detail("run_http_redact").unwrap();
    let txt = scrubbed.steps[0].output_text.as_deref().unwrap();
    assert!(!txt.contains(fake_key));
    assert!(txt.contains("<SECRET:AWS_ACCESS_KEY_1>"));
    assert!(txt.contains("<PII:EMAIL_1>"));

    let audit: Value = client
        .get(format!("{base}/api/v1/redactions?run_id=run_http_redact"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(audit["total_matches"], 2);
    // Verify span_id is non-null and matches the generated step span_id!
    assert_eq!(
        audit["recent_events"][0]["span_id"].as_str(),
        Some(scrubbed.steps[0].span_id.as_str())
    );

    // Invalid x-rolloutdb-redact header fails loudly with 400 Bad Request
    assert_eq!(
        client
            .post(format!("{base}/api/v1/ingest"))
            .header("x-rolloutdb-redact", "redcat_typo")
            .json(&json!({ "run_id": "bad_hdr", "steps": [] }))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::BAD_REQUEST
    );

    // Client cannot downgrade server floor (server floor = Audit; x-rolloutdb-redact: off stays Audit!)
    let downgrade_resp: Value = client
        .post(format!("{base}/api/v1/ingest"))
        .header("x-rolloutdb-redact", "off")
        .json(&json!({
            "run_id": "run_no_downgrade",
            "steps": [{ "step_index": 0, "kind": "TOOL", "name": "t", "output_text": format!("key={fake_key}") }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(downgrade_resp["redact_mode"], "audit");
    let no_down_audit: Value = client
        .get(format!("{base}/api/v1/redactions?run_id=run_no_downgrade"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(no_down_audit["total_matches"], 1);

    // 10. Hybrid RRF Search + OTLP /v1/traces + MCP hybrid_search
    let otlp_resp: Value = client
        .post(format!("{base}/v1/traces"))
        .json(&json!({
            "resourceSpans": [{
                "resource": { "attributes": [{ "key": "service.name", "value": { "stringValue": "otel-agent" } }] },
                "scopeSpans": [{
                    "spans": [{
                        "traceId": "trace_otlp_01",
                        "spanId": "sp_otlp_01",
                        "name": "chat claude-sonnet-4",
                        "startTimeUnixNano": "1735290000000000000",
                        "endTimeUnixNano": "1735290000500000000",
                        "attributes": [
                            { "key": "gen_ai.request.model", "value": { "stringValue": "claude-sonnet-4" } },
                            { "key": "gen_ai.usage.input_tokens", "value": { "intValue": "250" } },
                            { "key": "gen_ai.usage.output_tokens", "value": { "intValue": "40" } },
                            { "key": "gen_ai.completion", "value": { "stringValue": "HTTP 401 Unauthorized oauth token expired" } }
                        ]
                    }]
                }]
            }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(otlp_resp["ingested_runs"], 1);

    // Multi-batch OTLP appends second span without wiping first span!
    let otlp_resp2: Value = client
        .post(format!("{base}/v1/traces"))
        .header("x-rolloutdb-redact", "redact")
        .json(&json!({
            "resourceSpans": [{
                "resource": { "attributes": [{ "key": "service.name", "value": { "stringValue": "otel-agent" } }] },
                "scopeSpans": [{
                    "spans": [{
                        "traceId": "trace_otlp_01",
                        "spanId": "sp_otlp_02",
                        "parentSpanId": "sp_otlp_01",
                        "name": "tool.retry_auth",
                        "startTimeUnixNano": "1735290000600000000",
                        "endTimeUnixNano": "1735290000900000000",
                        "attributes": [
                            { "key": "gen_ai.tool.name", "value": { "stringValue": "auth_refresh" } },
                            { "key": "gen_ai.tool.result", "value": { "stringValue": "Refreshed for bob@corp.dev" } }
                        ]
                    }]
                }]
            }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(otlp_resp2["ingested_runs"], 1);
    let otlp_merged = store.get_run_detail("otlp_trace_otlp_01").unwrap();
    assert_eq!(otlp_merged.steps.len(), 2);
    assert!(!otlp_merged.steps[1].output_text.as_deref().unwrap().contains("bob@corp.dev"));

    // FTS5 punctuation / quotes never return 500
    assert_eq!(
        client
            .get(format!("{base}/api/v1/search/fts?q=foo-bar%20C%2B%2B%20%22unclosed"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::OK
    );

    // Hybrid search finds OTLP trace via semantic concept ("login credential rejected")
    let hyb: Value = client
        .get(format!("{base}/api/v1/search/hybrid?q=login%20credential%20rejected&limit=5"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(hyb["count"].as_u64().unwrap() >= 1);
    assert_eq!(hyb["hits"][0]["run_id"], "otlp_trace_otlp_01");

    // ATQL HYBRID SEARCH with trailing semicolon
    let atql_hyb: Value = client
        .post(format!("{base}/api/v1/query"))
        .json(&json!({ "query": "HYBRID SEARCH 'redis connection timeout' LIMIT 5;" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(atql_hyb["row_count"].as_u64().unwrap() >= 1);

    // MCP tools/list now has 12 tools including hybrid_search
    let mcp_tools: Value = client
        .post(format!("{base}/mcp"))
        .json(&json!({ "jsonrpc": "2.0", "id": 42, "method": "tools/list" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mcp_tools["result"]["tools"].as_array().unwrap().len(), 12);

    // 11. Guard DefaultBodyLimit::max(32 MiB) so >2 MiB batch ingests never hit HTTP 413
    let big_content = "x".repeat(2_500_000);
    let big_resp = client
        .post(format!("{base}/api/v1/ingest"))
        .json(&json!({
            "run_id": "run_big_payload_guard",
            "project": "limits",
            "steps": [{
                "step_index": 0,
                "kind": "TOOL",
                "name": "big_blob",
                "output_text": big_content
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(big_resp.status(), reqwest::StatusCode::CREATED);
}
