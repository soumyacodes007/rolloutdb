//! Transparent drop-in LLM Proxy:
//! - `POST /v1/chat/completions` (OpenAI / vLLM / OpenRouter — streaming SSE + non-streaming)
//! - `POST /v1/messages` (Anthropic Messages API — streaming SSE + non-streaming)
//!
//! Features:
//! - Byte-buffered `\n` SSE line splitting (safe across arbitrary multi-byte UTF-8 TCP chunk splits + EOF flush)
//! - Atomic `append_step_auto_index` eliminating concurrent `step_index` races and O(N²) reloads
//! - Captures full prompt messages, `tools` schema, `tool_calls`, `usage` + `cached_tokens` + `cache_creation_input_tokens`,
//!   exact `token_ids` & `logprobs`, latency, and estimated USD cost
//! - Zero-failure pass-through with infallible response construction (no `.unwrap()` panics)

use crate::api::resolve_redact_mode;
use crate::AppState;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures_util::StreamExt;
use rolloutdb_core::{Message, RunStatus, StepInput, StepKind, ToolCall};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

fn header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn build_proxy_response(
    status: StatusCode,
    resp_ct: &str,
    run_id: &str,
    upstream_headers: &reqwest::header::HeaderMap,
    body: Body,
) -> Response {
    let mut resp = Response::new(body);
    *resp.status_mut() = status;
    if let Ok(ct) = HeaderValue::from_str(resp_ct) {
        resp.headers_mut().insert(header::CONTENT_TYPE, ct);
    }
    if let Ok(rid) = HeaderValue::from_str(run_id) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-rolloutdb-run-id"), rid);
    }
    // Forward safe diagnostic & rate-limit headers from upstream
    for (k, v) in upstream_headers.iter() {
        let name = k.as_str().to_ascii_lowercase();
        let forward = name == "x-request-id"
            || name == "request-id"
            || name == "retry-after"
            || name == "openai-processing-ms"
            || name.starts_with("x-ratelimit-")
            || name.starts_with("anthropic-ratelimit-");
        if forward {
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(k.as_str().as_bytes()),
                HeaderValue::from_bytes(v.as_bytes()),
            ) {
                resp.headers_mut().insert(hn, hv);
            }
        }
    }
    resp
}

/// Drain complete `\n`-terminated lines from a raw byte buffer so multi-byte UTF-8 sequences
/// split across TCP chunks are never corrupted or dropped.
fn drain_complete_lines(buf: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
        let raw_line: Vec<u8> = buf.drain(..=pos).collect();
        let s = String::from_utf8_lossy(&raw_line).trim().to_string();
        lines.push(s);
    }
    lines
}

fn estimate_cost_usd(model: &str, input_tokens: u32, cached_tokens: u32, output_tokens: u32) -> f64 {
    let m = model.to_ascii_lowercase();
    let (in_rate, out_rate) = if m.contains("opus") {
        (15.0, 75.0)
    } else if m.contains("sonnet") || m.contains("gpt-4o") || m.contains("o3") {
        (3.0, 15.0)
    } else if m.contains("haiku") || m.contains("mini") || m.contains("flash") {
        (0.25, 1.25)
    } else if m.contains("deepseek") || m.contains("qwen") || m.contains("llama") {
        (0.30, 1.00)
    } else {
        (2.0, 8.0)
    };
    let uncached = input_tokens.saturating_sub(cached_tokens) as f64;
    let cached = cached_tokens as f64;
    (uncached * in_rate + cached * in_rate * 0.10 + output_tokens as f64 * out_rate) / 1_000_000.0
}

fn parse_openai_messages(body: &Value) -> Vec<Message> {
    let mut out = Vec::new();
    let Some(arr) = body.get("messages").and_then(|v| v.as_array()) else {
        return out;
    };
    for m in arr {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        let content = match m.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let name = m.get("name").and_then(|v| v.as_str()).map(str::to_string);
        let tool_call_id = m
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let tool_calls = parse_openai_tool_calls(m.get("tool_calls"));
        out.push(Message {
            role,
            content,
            name,
            tool_call_id,
            tool_calls,
        });
    }
    out
}

fn parse_openai_tool_calls(val: Option<&Value>) -> Vec<ToolCall> {
    let Some(arr) = val.and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    arr.iter()
        .enumerate()
        .map(|(i, tc)| {
            let id = tc
                .get("id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{i}"));
            let func = tc.get("function").unwrap_or(tc);
            let name = func
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("tool")
                .to_string();
            let arguments = match func.get("arguments") {
                Some(Value::String(s)) => serde_json::from_str(s).unwrap_or_else(|_| json!(s)),
                Some(v) => v.clone(),
                None => json!({}),
            };
            ToolCall {
                id,
                name,
                arguments,
            }
        })
        .collect()
}

fn extract_openai_rl_tensors(
    resp: &Value,
) -> (Option<Vec<u32>>, Option<Vec<f32>>, Option<Vec<bool>>) {
    let Some(choice) = resp
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
    else {
        return (None, None, None);
    };
    let mut token_ids: Option<Vec<u32>> = choice
        .get("token_ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());

    let mut logprobs: Option<Vec<f32>> = None;
    if let Some(lp_arr) = choice
        .get("logprobs")
        .and_then(|lp| lp.get("content"))
        .and_then(|c| c.as_array())
    {
        let mut lps = Vec::with_capacity(lp_arr.len());
        let mut derived_ids = Vec::with_capacity(lp_arr.len());
        let mut all_have_ids = true;
        for item in lp_arr {
            if let Some(lp) = item.get("logprob").and_then(|v| v.as_f64()) {
                let f = (lp as f32).clamp(-65_000.0, 65_000.0);
                if f.is_finite() {
                    lps.push(f);
                }
            }
            if let Some(tid) = item
                .get("token_id")
                .and_then(|v| v.as_u64())
                .and_then(|n| u32::try_from(n).ok())
            {
                derived_ids.push(tid);
            } else {
                all_have_ids = false;
            }
        }
        if !lps.is_empty() {
            logprobs = Some(lps);
        }
        if token_ids.is_none() && all_have_ids && !derived_ids.is_empty() {
            token_ids = Some(derived_ids);
        }
    }

    if let (Some(tids), Some(lps)) = (&token_ids, &logprobs) {
        if tids.len() != lps.len() {
            logprobs = None;
        }
    }
    let loss_mask = token_ids.as_ref().map(|t| vec![true; t.len()]);
    (token_ids, logprobs, loss_mask)
}

#[derive(Default)]
struct OpenAiStreamAcc {
    final_model: String,
    content: String,
    tool_calls: BTreeMap<usize, (String, String, String)>,
    in_tok: u32,
    out_tok: u32,
    cached_tok: u32,
    logprobs: Vec<f32>,
    token_ids: Vec<u32>,
}

impl OpenAiStreamAcc {
    fn ingest_line(&mut self, line: &str) {
        let Some(data) = line.strip_prefix("data:") else {
            return;
        };
        let data = data.trim();
        if data == "[DONE]" || data.is_empty() {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return;
        };
        if let Some(m) = v.get("model").and_then(|x| x.as_str()) {
            self.final_model = m.to_string();
        }
        if let Some(u) = v.get("usage") {
            self.in_tok = u
                .get("prompt_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(self.in_tok as u64) as u32;
            self.out_tok = u
                .get("completion_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(self.out_tok as u64) as u32;
            self.cached_tok = u
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(self.cached_tok as u64) as u32;
        }
        if let Some(choice) = v.pointer("/choices/0") {
            if let Some(c) = choice.pointer("/delta/content").and_then(|x| x.as_str()) {
                self.content.push_str(c);
            }
            if let Some(tcs) = choice.pointer("/delta/tool_calls").and_then(|x| x.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                    let entry = self
                        .tool_calls
                        .entry(idx)
                        .or_insert_with(|| (format!("call_{idx}"), String::new(), String::new()));
                    if let Some(id) = tc.get("id").and_then(|x| x.as_str()).filter(|s| !s.is_empty())
                    {
                        entry.0 = id.to_string();
                    }
                    if let Some(name) = tc.pointer("/function/name").and_then(|x| x.as_str()) {
                        entry.1.push_str(name);
                    }
                    if let Some(args) = tc.pointer("/function/arguments").and_then(|x| x.as_str()) {
                        entry.2.push_str(args);
                    }
                }
            }
            if let Some(lps) = choice.pointer("/logprobs/content").and_then(|x| x.as_array()) {
                for item in lps {
                    if let Some(lp) = item.get("logprob").and_then(|x| x.as_f64()) {
                        let f = (lp as f32).clamp(-65_000.0, 65_000.0);
                        if f.is_finite() {
                            self.logprobs.push(f);
                        }
                    }
                    if let Some(tid) = item
                        .get("token_id")
                        .and_then(|x| x.as_u64())
                        .and_then(|n| u32::try_from(n).ok())
                    {
                        self.token_ids.push(tid);
                    }
                }
            }
        }
    }
}

/// Drop-in OpenAI / vLLM / OpenRouter `/v1/chat/completions` proxy.
pub async fn openai_chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> Response {
    let started = Instant::now();
    let req_json: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({ "error": { "message": format!("invalid JSON: {e}") } })),
            )
                .into_response();
        }
    };

    let run_id = header_str(&headers, "x-rolloutdb-run-id")
        .unwrap_or_else(|| format!("proxy_{}", &uuid::Uuid::new_v4().simple().to_string()[..12]));
    let project = header_str(&headers, "x-rolloutdb-project").unwrap_or_else(|| "proxy".into());
    let redact_mode = resolve_redact_mode(&headers, state.default_redact_mode)
        .unwrap_or(state.default_redact_mode);
    let model = req_json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let input_messages = parse_openai_messages(&req_json);
    let tools_schema = req_json.get("tools").cloned();

    let target_url = format!("{}/v1/chat/completions", state.openai_upstream);
    let mut up_req = state
        .http_client
        .post(&target_url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body_bytes);

    for fwd in ["authorization", "http-referer", "x-title", "openai-organization"] {
        if let Some(val) = headers.get(fwd) {
            up_req = up_req.header(fwd, val);
        }
    }

    let up_resp = match up_req.send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                axum::Json(json!({ "error": { "message": format!("upstream error: {e}") } })),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(up_resp.status().as_u16()).unwrap_or(StatusCode::OK);
    let up_headers = up_resp.headers().clone();
    let resp_ct = up_headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or(if is_stream {
            "text/event-stream"
        } else {
            "application/json"
        })
        .to_string();

    if is_stream && status.is_success() {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let state_bg = state.clone();
        let run_id_bg = run_id.clone();

        tokio::spawn(async move {
            let mut stream = up_resp.bytes_stream();
            let mut raw_buf: Vec<u8> = Vec::new();
            let mut acc = OpenAiStreamAcc {
                final_model: model,
                ..Default::default()
            };
            let mut stream_err: Option<String> = None;

            while let Some(chunk_res) = stream.next().await {
                match chunk_res {
                    Ok(chunk) => {
                        raw_buf.extend_from_slice(&chunk);
                        for line in drain_complete_lines(&mut raw_buf) {
                            acc.ingest_line(&line);
                        }
                        if tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        stream_err = Some(format!("upstream stream error: {e}"));
                        let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                        break;
                    }
                }
            }
            // Flush any trailing line without terminating `\n`
            if !raw_buf.is_empty() {
                let tail = String::from_utf8_lossy(&raw_buf).trim().to_string();
                acc.ingest_line(&tail);
            }

            let dur_ms = started.elapsed().as_millis() as u64;
            let tool_calls: Vec<ToolCall> = acc
                .tool_calls
                .into_values()
                .map(|(id, name, args)| ToolCall {
                    id,
                    name,
                    arguments: serde_json::from_str(&args).unwrap_or_else(|_| json!(args)),
                })
                .collect();
            let cost =
                estimate_cost_usd(&acc.final_model, acc.in_tok, acc.cached_tok, acc.out_tok);
            let tids = if !acc.token_ids.is_empty() {
                Some(acc.token_ids)
            } else {
                None
            };
            let lps = match (&tids, acc.logprobs.is_empty()) {
                (Some(t), false) if t.len() == acc.logprobs.len() => Some(acc.logprobs),
                (None, false) => Some(acc.logprobs),
                _ => None,
            };
            let mask = tids.as_ref().map(|t| vec![true; t.len()]);

            let step = StepInput {
                span_id: None,
                parent_span_id: None,
                step_index: 0,
                kind: StepKind::Llm,
                name: format!("openai.chat.completions ({})", acc.final_model),
                status: if stream_err.is_some() {
                    RunStatus::Error
                } else {
                    RunStatus::Ok
                },
                model: Some(acc.final_model),
                tool_name: None,
                input_messages,
                tools_schema,
                input_text: None,
                output_text: if acc.content.is_empty() {
                    None
                } else {
                    Some(acc.content)
                },
                tool_calls,
                error_message: stream_err,
                input_tokens: acc.in_tok,
                output_tokens: acc.out_tok,
                cached_tokens: acc.cached_tok,
                cost_usd: cost,
                duration_ms: dur_ms,
                started_at: None,
                token_ids: tids,
                logprobs: lps,
                loss_mask: mask,
                metadata: BTreeMap::new(),
            };

            let store = state_bg.store.clone();
            let rid = run_id_bg.clone();
            let proj = project.clone();
            match tokio::task::spawn_blocking(move || store.append_step_with_redact(&rid, &proj, step, redact_mode, true)).await {
                Ok(Ok(_)) => state_bg.emit(
                    "step_appended",
                    &run_id_bg,
                    format!("Captured streamed OpenAI turn on {run_id_bg}"),
                ),
                Ok(Err(e)) => tracing::warn!(run_id = %run_id_bg, error = %e, "failed to record streamed OpenAI step"),
                Err(e) => tracing::warn!(run_id = %run_id_bg, error = %e, "recording task panicked"),
            }
        });

        return build_proxy_response(
            status,
            &resp_ct,
            &run_id,
            &up_headers,
            Body::from_stream(ReceiverStream::new(rx)),
        );
    }

    // Non-streaming OpenAI path (including non-JSON upstream errors)
    let resp_bytes = match up_resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                axum::Json(json!({ "error": { "message": format!("upstream read error: {e}") } })),
            )
                .into_response();
        }
    };

    let dur_ms = started.elapsed().as_millis() as u64;
    let step = match serde_json::from_slice::<Value>(&resp_bytes) {
        Ok(resp_json) => {
            let final_model = resp_json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or(&model)
                .to_string();
            let output_text = resp_json
                .pointer("/choices/0/message/content")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let tool_calls =
                parse_openai_tool_calls(resp_json.pointer("/choices/0/message/tool_calls"));
            let in_tok = resp_json
                .pointer("/usage/prompt_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let out_tok = resp_json
                .pointer("/usage/completion_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let cached_tok = resp_json
                .pointer("/usage/prompt_tokens_details/cached_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let err_msg = if !status.is_success() {
                resp_json
                    .pointer("/error/message")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .or_else(|| Some(format!("HTTP {status}")))
            } else {
                None
            };
            let (token_ids, logprobs, loss_mask) = extract_openai_rl_tensors(&resp_json);
            let cost = estimate_cost_usd(&final_model, in_tok, cached_tok, out_tok);
            StepInput {
                span_id: None,
                parent_span_id: None,
                step_index: 0,
                kind: StepKind::Llm,
                name: format!("openai.chat.completions ({final_model})"),
                status: if err_msg.is_some() {
                    RunStatus::Error
                } else {
                    RunStatus::Ok
                },
                model: Some(final_model),
                tool_name: None,
                input_messages,
                tools_schema,
                input_text: None,
                output_text,
                tool_calls,
                error_message: err_msg,
                input_tokens: in_tok,
                output_tokens: out_tok,
                cached_tokens: cached_tok,
                cost_usd: cost,
                duration_ms: dur_ms,
                started_at: None,
                token_ids,
                logprobs,
                loss_mask,
                metadata: BTreeMap::new(),
            }
        }
        Err(_) => {
            let body_preview: String = String::from_utf8_lossy(&resp_bytes)
                .chars()
                .take(400)
                .collect();
            StepInput {
                span_id: None,
                parent_span_id: None,
                step_index: 0,
                kind: StepKind::Llm,
                name: format!("openai.chat.completions ({model})"),
                status: RunStatus::Error,
                model: Some(model),
                tool_name: None,
                input_messages,
                tools_schema,
                input_text: None,
                output_text: None,
                tool_calls: vec![],
                error_message: Some(format!("Upstream HTTP {status}: {body_preview}")),
                input_tokens: 0,
                output_tokens: 0,
                cached_tokens: 0,
                cost_usd: 0.0,
                duration_ms: dur_ms,
                started_at: None,
                token_ids: None,
                logprobs: None,
                loss_mask: None,
                metadata: BTreeMap::new(),
            }
        }
    };

    let store = state.store.clone();
    let rid = run_id.clone();
    let proj = project.clone();
    match tokio::task::spawn_blocking(move || store.append_step_with_redact(&rid, &proj, step, redact_mode, true)).await {
        Ok(Ok(_)) => state.emit("step_appended", &run_id, format!("Captured OpenAI turn on {run_id}")),
        Ok(Err(e)) => tracing::warn!(run_id = %run_id, error = %e, "failed to record OpenAI step"),
        Err(e) => tracing::warn!(run_id = %run_id, error = %e, "recording task panicked"),
    }

    build_proxy_response(status, &resp_ct, &run_id, &up_headers, Body::from(resp_bytes))
}

fn parse_anthropic_messages(body: &Value) -> Vec<Message> {
    let mut out = Vec::new();
    if let Some(sys) = body.get("system") {
        let sys_text = match sys {
            Value::String(s) => s.clone(),
            Value::Array(blocks) => blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            other => other.to_string(),
        };
        if !sys_text.is_empty() {
            out.push(Message {
                role: "system".into(),
                content: sys_text,
                name: None,
                tool_call_id: None,
                tool_calls: vec![],
            });
        }
    }
    if let Some(arr) = body.get("messages").and_then(|v| v.as_array()) {
        for m in arr {
            let role = m
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let mut texts = Vec::new();
            let mut tool_calls = Vec::new();
            match m.get("content") {
                Some(Value::String(s)) => texts.push(s.clone()),
                Some(Value::Array(blocks)) => {
                    for b in blocks {
                        match b.get("type").and_then(|v| v.as_str()) {
                            Some("text") => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    texts.push(t.to_string());
                                }
                            }
                            Some("tool_use") => {
                                tool_calls.push(ToolCall {
                                    id: b
                                        .get("id")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("tu")
                                        .into(),
                                    name: b
                                        .get("name")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("tool")
                                        .into(),
                                    arguments: b.get("input").cloned().unwrap_or_else(|| json!({})),
                                });
                            }
                            Some("tool_result") => {
                                let content = b
                                    .get("content")
                                    .map(|v| {
                                        v.as_str()
                                            .map(str::to_string)
                                            .unwrap_or_else(|| v.to_string())
                                    })
                                    .unwrap_or_default();
                                texts.push(content);
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            out.push(Message {
                role,
                content: texts.join("\n"),
                name: None,
                tool_call_id: None,
                tool_calls,
            });
        }
    }
    out
}

#[derive(Default)]
struct AnthropicStreamAcc {
    final_model: String,
    text: String,
    tool_blocks: BTreeMap<usize, (String, String, String)>,
    input_tokens: u32,
    cache_read_tokens: u32,
    cache_create_tokens: u32,
    output_tokens: u32,
}

impl AnthropicStreamAcc {
    fn ingest_line(&mut self, line: &str) {
        let Some(data) = line.strip_prefix("data:") else {
            return;
        };
        let data = data.trim();
        if data.is_empty() {
            return;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return;
        };
        match v.get("type").and_then(|t| t.as_str()) {
            Some("message_start") => {
                if let Some(m) = v.pointer("/message/model").and_then(|x| x.as_str()) {
                    self.final_model = m.to_string();
                }
                if let Some(u) = v.pointer("/message/usage") {
                    self.input_tokens = u
                        .get("input_tokens")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(self.input_tokens as u64) as u32;
                    self.cache_read_tokens = u
                        .get("cache_read_input_tokens")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(self.cache_read_tokens as u64) as u32;
                    self.cache_create_tokens = u
                        .get("cache_creation_input_tokens")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(self.cache_create_tokens as u64) as u32;
                    self.output_tokens = u
                        .get("output_tokens")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(self.output_tokens as u64) as u32;
                }
            }
            Some("content_block_start") => {
                let idx = v.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                if let Some(cb) = v.get("content_block") {
                    if cb.get("type").and_then(|t| t.as_str()) == Some("tool_use") {
                        let id = cb
                            .get("id")
                            .and_then(|x| x.as_str())
                            .unwrap_or("tu")
                            .to_string();
                        let name = cb
                            .get("name")
                            .and_then(|x| x.as_str())
                            .unwrap_or("tool")
                            .to_string();
                        self.tool_blocks.insert(idx, (id, name, String::new()));
                    }
                }
            }
            Some("content_block_delta") => {
                let idx = v.get("index").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                if let Some(delta) = v.get("delta") {
                    match delta.get("type").and_then(|t| t.as_str()) {
                        Some("text_delta") => {
                            if let Some(t) = delta.get("text").and_then(|x| x.as_str()) {
                                self.text.push_str(t);
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(part) = delta.get("partial_json").and_then(|x| x.as_str()) {
                                if let Some(entry) = self.tool_blocks.get_mut(&idx) {
                                    entry.2.push_str(part);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Some("message_delta") => {
                if let Some(out) = v.pointer("/usage/output_tokens").and_then(|x| x.as_u64()) {
                    self.output_tokens = out as u32;
                }
            }
            _ => {}
        }
    }
}

/// Drop-in Anthropic Messages API `/v1/messages` proxy (streaming SSE + non-streaming).
pub async fn anthropic_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> Response {
    let started = Instant::now();
    let req_json: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(json!({ "error": { "message": format!("invalid JSON: {e}") } })),
            )
                .into_response();
        }
    };

    let run_id = header_str(&headers, "x-rolloutdb-run-id")
        .unwrap_or_else(|| format!("anth_{}", &uuid::Uuid::new_v4().simple().to_string()[..12]));
    let project = header_str(&headers, "x-rolloutdb-project").unwrap_or_else(|| "proxy".into());
    let redact_mode = resolve_redact_mode(&headers, state.default_redact_mode)
        .unwrap_or(state.default_redact_mode);
    let model = req_json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("claude-sonnet-4")
        .to_string();
    let is_stream = req_json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let input_messages = parse_anthropic_messages(&req_json);
    let tools_schema = req_json.get("tools").cloned();

    let target_url = format!("{}/v1/messages", state.anthropic_upstream);
    let mut up_req = state
        .http_client
        .post(&target_url)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body_bytes);

    for fwd in ["x-api-key", "anthropic-version", "anthropic-beta", "authorization"] {
        if let Some(val) = headers.get(fwd) {
            up_req = up_req.header(fwd, val);
        }
    }

    let up_resp = match up_req.send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                axum::Json(json!({ "error": { "message": format!("upstream error: {e}") } })),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(up_resp.status().as_u16()).unwrap_or(StatusCode::OK);
    let up_headers = up_resp.headers().clone();
    let resp_ct = up_headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or(if is_stream {
            "text/event-stream"
        } else {
            "application/json"
        })
        .to_string();

    if is_stream && status.is_success() {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let state_bg = state.clone();
        let run_id_bg = run_id.clone();

        tokio::spawn(async move {
            let mut stream = up_resp.bytes_stream();
            let mut raw_buf: Vec<u8> = Vec::new();
            let mut acc = AnthropicStreamAcc {
                final_model: model,
                ..Default::default()
            };
            let mut stream_err: Option<String> = None;

            while let Some(chunk_res) = stream.next().await {
                match chunk_res {
                    Ok(chunk) => {
                        raw_buf.extend_from_slice(&chunk);
                        for line in drain_complete_lines(&mut raw_buf) {
                            acc.ingest_line(&line);
                        }
                        if tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        stream_err = Some(format!("upstream stream error: {e}"));
                        let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                        break;
                    }
                }
            }
            if !raw_buf.is_empty() {
                let tail = String::from_utf8_lossy(&raw_buf).trim().to_string();
                acc.ingest_line(&tail);
            }

            let dur_ms = started.elapsed().as_millis() as u64;
            let total_in = acc
                .input_tokens
                .saturating_add(acc.cache_read_tokens)
                .saturating_add(acc.cache_create_tokens);
            let cost =
                estimate_cost_usd(&acc.final_model, total_in, acc.cache_read_tokens, acc.output_tokens);
            let tool_calls: Vec<ToolCall> = acc
                .tool_blocks
                .into_values()
                .map(|(id, name, args)| ToolCall {
                    id,
                    name,
                    arguments: serde_json::from_str(&args).unwrap_or_else(|_| json!(args)),
                })
                .collect();

            let step = StepInput {
                span_id: None,
                parent_span_id: None,
                step_index: 0,
                kind: StepKind::Llm,
                name: format!("anthropic.messages ({})", acc.final_model),
                status: if stream_err.is_some() {
                    RunStatus::Error
                } else {
                    RunStatus::Ok
                },
                model: Some(acc.final_model),
                tool_name: None,
                input_messages,
                tools_schema,
                input_text: None,
                output_text: if acc.text.is_empty() {
                    None
                } else {
                    Some(acc.text)
                },
                tool_calls,
                error_message: stream_err,
                input_tokens: total_in,
                output_tokens: acc.output_tokens,
                cached_tokens: acc.cache_read_tokens,
                cost_usd: cost,
                duration_ms: dur_ms,
                started_at: None,
                token_ids: None,
                logprobs: None,
                loss_mask: None,
                metadata: BTreeMap::new(),
            };

            let store = state_bg.store.clone();
            let rid = run_id_bg.clone();
            let proj = project.clone();
            match tokio::task::spawn_blocking(move || store.append_step_with_redact(&rid, &proj, step, redact_mode, true)).await {
                Ok(Ok(_)) => state_bg.emit(
                    "step_appended",
                    &run_id_bg,
                    format!("Captured streamed Anthropic turn on {run_id_bg}"),
                ),
                Ok(Err(e)) => tracing::warn!(run_id = %run_id_bg, error = %e, "failed to record streamed Anthropic step"),
                Err(e) => tracing::warn!(run_id = %run_id_bg, error = %e, "recording task panicked"),
            }
        });

        return build_proxy_response(
            status,
            &resp_ct,
            &run_id,
            &up_headers,
            Body::from_stream(ReceiverStream::new(rx)),
        );
    }

    // Non-streaming Anthropic path
    let resp_bytes = match up_resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                axum::Json(json!({ "error": { "message": format!("upstream read error: {e}") } })),
            )
                .into_response();
        }
    };

    let dur_ms = started.elapsed().as_millis() as u64;
    let step = match serde_json::from_slice::<Value>(&resp_bytes) {
        Ok(resp_json) => {
            let final_model = resp_json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or(&model)
                .to_string();
            let mut texts = Vec::new();
            let mut tool_calls = Vec::new();
            if let Some(blocks) = resp_json.get("content").and_then(|v| v.as_array()) {
                for b in blocks {
                    match b.get("type").and_then(|v| v.as_str()) {
                        Some("text") => {
                            if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                texts.push(t.to_string());
                            }
                        }
                        Some("tool_use") => {
                            tool_calls.push(ToolCall {
                                id: b
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("tu")
                                    .into(),
                                name: b
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("tool")
                                    .into(),
                                arguments: b.get("input").cloned().unwrap_or_else(|| json!({})),
                            });
                        }
                        _ => {}
                    }
                }
            }
            let in_tok = resp_json
                .pointer("/usage/input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let cached_tok = resp_json
                .pointer("/usage/cache_read_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let cache_create_tok = resp_json
                .pointer("/usage/cache_creation_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let out_tok = resp_json
                .pointer("/usage/output_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let err_msg = if !status.is_success() {
                resp_json
                    .pointer("/error/message")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .or_else(|| Some(format!("HTTP {status}")))
            } else {
                None
            };
            let total_in = in_tok
                .saturating_add(cached_tok)
                .saturating_add(cache_create_tok);
            let cost = estimate_cost_usd(&final_model, total_in, cached_tok, out_tok);
            StepInput {
                span_id: None,
                parent_span_id: None,
                step_index: 0,
                kind: StepKind::Llm,
                name: format!("anthropic.messages ({final_model})"),
                status: if err_msg.is_some() {
                    RunStatus::Error
                } else {
                    RunStatus::Ok
                },
                model: Some(final_model),
                tool_name: None,
                input_messages,
                tools_schema,
                input_text: None,
                output_text: if texts.is_empty() {
                    None
                } else {
                    Some(texts.join("\n"))
                },
                tool_calls,
                error_message: err_msg,
                input_tokens: total_in,
                output_tokens: out_tok,
                cached_tokens: cached_tok,
                cost_usd: cost,
                duration_ms: dur_ms,
                started_at: None,
                token_ids: None,
                logprobs: None,
                loss_mask: None,
                metadata: BTreeMap::new(),
            }
        }
        Err(_) => {
            let body_preview: String = String::from_utf8_lossy(&resp_bytes)
                .chars()
                .take(400)
                .collect();
            StepInput {
                span_id: None,
                parent_span_id: None,
                step_index: 0,
                kind: StepKind::Llm,
                name: format!("anthropic.messages ({model})"),
                status: RunStatus::Error,
                model: Some(model),
                tool_name: None,
                input_messages,
                tools_schema,
                input_text: None,
                output_text: None,
                tool_calls: vec![],
                error_message: Some(format!("Upstream HTTP {status}: {body_preview}")),
                input_tokens: 0,
                output_tokens: 0,
                cached_tokens: 0,
                cost_usd: 0.0,
                duration_ms: dur_ms,
                started_at: None,
                token_ids: None,
                logprobs: None,
                loss_mask: None,
                metadata: BTreeMap::new(),
            }
        }
    };

    let store = state.store.clone();
    let rid = run_id.clone();
    let proj = project.clone();
    match tokio::task::spawn_blocking(move || store.append_step_with_redact(&rid, &proj, step, redact_mode, true)).await {
        Ok(Ok(_)) => state.emit(
            "step_appended",
            &run_id,
            format!("Captured Anthropic turn on {run_id}"),
        ),
        Ok(Err(e)) => tracing::warn!(run_id = %run_id, error = %e, "failed to record Anthropic step"),
        Err(e) => tracing::warn!(run_id = %run_id, error = %e, "recording task panicked"),
    }

    build_proxy_response(status, &resp_ct, &run_id, &up_headers, Body::from(resp_bytes))
}
