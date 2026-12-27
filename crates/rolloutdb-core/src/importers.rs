//! Multi-format Trajectory Importers:
//! 1. OpenTelemetry OTLP JSON (`gen_ai.*` semantic conventions for `POST /v1/traces`)
//! 2. Harbor / Inspect AI `.eval` JSON
//! 3. ATIF (Agent Trajectory Interchange Format) JSON / JSONL
//! 4. Native RolloutDB JSON / JSONL
//! 5. Apache Parquet round-trip importer (`runs.parquet` + `steps.parquet`)

use crate::error::{Result, RolloutError};
use crate::models::{IngestRunRequest, Message, RunStatus, RunSummary, StepInput, StepKind, ToolCall};
use crate::store::RolloutStore;
use arrow_array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray,
    UInt32Array, UInt64Array,
};
use chrono::{DateTime, TimeZone, Utc};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rolloutdb_redact::RedactMode;
use rusqlite::params;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::path::Path;

const MAX_PARQUET_STEPS: usize = 500_000;
const MAX_PARQUET_RUNS: usize = 200_000;

// =======================================
// 1. OpenTelemetry OTLP JSON (`gen_ai.*`)
// =======================================

fn otlp_attr_map(attrs: Option<&Value>) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    let Some(arr) = attrs.and_then(|v| v.as_array()) else {
        return map;
    };
    for item in arr {
        let Some(key) = item.get("key").and_then(|v| v.as_str()) else {
            continue;
        };
        if let Some(val_obj) = item.get("value").and_then(|v| v.as_object()) {
            let extracted = if let Some(s) = val_obj.get("stringValue") {
                s.clone()
            } else if let Some(i) = val_obj.get("intValue") {
                if let Some(s) = i.as_str() {
                    s.parse::<i64>().map(|n| json!(n)).unwrap_or_else(|_| i.clone())
                } else {
                    i.clone()
                }
            } else if let Some(d) = val_obj.get("doubleValue") {
                d.clone()
            } else if let Some(b) = val_obj.get("boolValue") {
                b.clone()
            } else {
                Value::Object(val_obj.clone())
            };
            map.insert(key.to_string(), extracted);
        }
    }
    map
}

fn attr_str(map: &BTreeMap<String, Value>, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(v) = map.get(*k) {
            if let Some(s) = v.as_str() {
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            } else if !v.is_null() {
                return Some(v.to_string());
            }
        }
    }
    None
}

fn attr_u32(map: &BTreeMap<String, Value>, keys: &[&str]) -> u32 {
    for k in keys {
        if let Some(v) = map.get(*k) {
            if let Some(n) = v.as_u64() {
                return u32::try_from(n).unwrap_or(u32::MAX);
            }
            if let Some(s) = v.as_str() {
                if let Ok(n) = s.parse::<u32>() {
                    return n;
                }
            }
        }
    }
    0
}

fn parse_nanos(v: Option<&Value>) -> Option<u64> {
    let val = v?;
    val.as_u64()
        .or_else(|| val.as_str().and_then(|s| s.parse::<u64>().ok()))
}

fn nanos_to_dt(ns: u64) -> DateTime<Utc> {
    let secs = (ns / 1_000_000_000) as i64;
    let sub_ns = (ns % 1_000_000_000) as u32;
    Utc.timestamp_opt(secs, sub_ns)
        .single()
        .unwrap_or_else(Utc::now)
}

fn is_otlp_error_status(status_obj: Option<&Value>) -> bool {
    let Some(code) = status_obj.and_then(|s| s.get("code")) else {
        return false;
    };
    if let Some(n) = code.as_i64() {
        return n == 2;
    }
    if let Some(s) = code.as_str() {
        let up = s.to_ascii_uppercase();
        return up == "2" || up == "STATUS_CODE_ERROR" || up == "ERROR";
    }
    false
}

/// Parse an OTLP JSON `ExportTraceServiceRequest` (`resourceSpans`) into `IngestRunRequest`s
/// grouped by `traceId`, preserving trace-scoped parent-child span waterfalls, `span.events`,
/// and `gen_ai.*` semantic attributes.
pub fn parse_otlp_traces_json(payload: &Value) -> Result<Vec<IngestRunRequest>> {
    let Some(res_spans) = payload.get("resourceSpans").and_then(|v| v.as_array()) else {
        return Err(RolloutError::InvalidInput(
            "OTLP payload missing 'resourceSpans' array".into(),
        ));
    };

    struct RawSpan {
        start_ns: u64,
        is_child: bool,
        step: StepInput,
    }
    let mut by_trace: BTreeMap<String, (String, Option<String>, HashSet<String>, Vec<RawSpan>)> =
        BTreeMap::new();

    for rs in res_spans {
        let res_attrs = otlp_attr_map(rs.pointer("/resource/attributes"));
        let service_name = attr_str(&res_attrs, &["service.name"]).unwrap_or_else(|| "otlp".into());

        let Some(scope_spans) = rs.get("scopeSpans").and_then(|v| v.as_array()) else {
            continue;
        };
        for ss in scope_spans {
            let Some(spans) = ss.get("spans").and_then(|v| v.as_array()) else {
                continue;
            };
            for sp in spans {
                let trace_id = sp
                    .get("traceId")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("otlp_trace")
                    .to_string();
                // Scope span IDs by trace_id so independent traces with identical short spanIds never collide
                let span_id = sp
                    .get("spanId")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| format!("otlp_{trace_id}_{s}"));
                let parent_span_id = sp
                    .get("parentSpanId")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty() && !s.chars().all(|c| c == '0'))
                    .map(|s| format!("otlp_{trace_id}_{s}"));
                let name = sp
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("span")
                    .to_string();

                let attrs = otlp_attr_map(sp.get("attributes"));
                let op_name = attr_str(&attrs, &["gen_ai.operation.name", "openinference.span.kind"]);
                let model = attr_str(
                    &attrs,
                    &[
                        "gen_ai.response.model",
                        "gen_ai.request.model",
                        "llm.model_name",
                    ],
                );
                let tool_name = attr_str(&attrs, &["gen_ai.tool.name", "tool.name"]);

                let kind = if tool_name.is_some()
                    || op_name.as_deref().is_some_and(|o| {
                        o.eq_ignore_ascii_case("execute_tool") || o.eq_ignore_ascii_case("tool")
                    }) {
                    StepKind::Tool
                } else if model.is_some()
                    || op_name.as_deref().is_some_and(|o| {
                        o.contains("chat")
                            || o.contains("completion")
                            || o.eq_ignore_ascii_case("llm")
                    }) {
                    StepKind::Llm
                } else if op_name.as_deref().is_some_and(|o| {
                    o.eq_ignore_ascii_case("invoke_agent") || o.eq_ignore_ascii_case("agent")
                }) || parent_span_id.is_none()
                {
                    StepKind::Agent
                } else {
                    StepKind::Tool
                };

                let status_err = is_otlp_error_status(sp.get("status"));
                let mut status_msg = sp
                    .pointer("/status/message")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);

                let start_ns = parse_nanos(sp.get("startTimeUnixNano")).unwrap_or(0);
                let end_ns = parse_nanos(sp.get("endTimeUnixNano")).unwrap_or(start_ns);
                let duration_ms = end_ns.saturating_sub(start_ns) / 1_000_000;

                let input_tokens = attr_u32(
                    &attrs,
                    &["gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens"],
                );
                let output_tokens = attr_u32(
                    &attrs,
                    &[
                        "gen_ai.usage.output_tokens",
                        "gen_ai.usage.completion_tokens",
                    ],
                );
                let cached_tokens = attr_u32(
                    &attrs,
                    &[
                        "gen_ai.usage.cache_read_input_tokens",
                        "gen_ai.usage.cached_tokens",
                    ],
                );

                let mut input_text = attr_str(
                    &attrs,
                    &["gen_ai.prompt", "input.value", "gen_ai.tool.arguments"],
                );
                let mut output_text = attr_str(
                    &attrs,
                    &["gen_ai.completion", "output.value", "gen_ai.tool.result"],
                );

                let mut input_messages = Vec::new();
                if let Some(sys) = attr_str(&attrs, &["gen_ai.system_instructions"]) {
                    input_messages.push(Message {
                        role: "system".into(),
                        content: sys,
                        name: None,
                        tool_call_id: None,
                        tool_calls: vec![],
                    });
                }

                // Extract OpenTelemetry GenAI & exception span events (`gen_ai.*.message`, `gen_ai.choice`, `exception`)
                let mut saw_exception_event = false;
                if let Some(events) = sp.get("events").and_then(|v| v.as_array()) {
                    for ev in events {
                        let ev_name = ev.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let ev_attrs = otlp_attr_map(ev.get("attributes"));
                        match ev_name {
                            "gen_ai.system.message" => {
                                if let Some(c) = attr_str(&ev_attrs, &["content", "gen_ai.prompt"]) {
                                    input_messages.push(Message {
                                        role: "system".into(),
                                        content: c,
                                        name: None,
                                        tool_call_id: None,
                                        tool_calls: vec![],
                                    });
                                }
                            }
                            "gen_ai.user.message" => {
                                if let Some(c) = attr_str(&ev_attrs, &["content", "gen_ai.prompt"]) {
                                    if input_text.is_none() {
                                        input_text = Some(c.clone());
                                    }
                                    input_messages.push(Message {
                                        role: "user".into(),
                                        content: c,
                                        name: None,
                                        tool_call_id: None,
                                        tool_calls: vec![],
                                    });
                                }
                            }
                            "gen_ai.assistant.message" | "gen_ai.choice" => {
                                if let Some(c) =
                                    attr_str(&ev_attrs, &["content", "message", "gen_ai.completion"])
                                {
                                    if output_text.is_none() {
                                        output_text = Some(c);
                                    }
                                }
                            }
                            "exception" => {
                                saw_exception_event = true;
                                if status_msg.is_none() {
                                    status_msg = attr_str(
                                        &ev_attrs,
                                        &["exception.message", "exception.type"],
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }

                if kind == StepKind::Llm && input_messages.is_empty() {
                    if let Some(ref p) = input_text {
                        input_messages.push(Message {
                            role: "user".into(),
                            content: p.clone(),
                            name: None,
                            tool_call_id: None,
                            tool_calls: vec![],
                        });
                    }
                }

                let status = if status_err || saw_exception_event {
                    RunStatus::Error
                } else {
                    RunStatus::Ok
                };

                let entry = by_trace.entry(trace_id.clone()).or_insert_with(|| {
                    (service_name.clone(), None, HashSet::new(), Vec::new())
                });
                // Deduplicate duplicate span_id inside the same OTLP batch
                if let Some(ref sid) = span_id {
                    if !entry.2.insert(sid.clone()) {
                        continue;
                    }
                }
                if entry.1.is_none() && model.is_some() {
                    entry.1 = model.clone();
                }
                let is_child = parent_span_id.is_some();
                entry.3.push(RawSpan {
                    start_ns,
                    is_child,
                    step: StepInput {
                        span_id,
                        parent_span_id,
                        step_index: 0,
                        kind,
                        name,
                        status,
                        model,
                        tool_name,
                        input_messages,
                        tools_schema: None,
                        input_text,
                        output_text,
                        tool_calls: vec![],
                        error_message: if status == RunStatus::Error {
                            status_msg.or_else(|| Some("OTLP span error".into()))
                        } else {
                            None
                        },
                        input_tokens,
                        output_tokens,
                        cached_tokens,
                        cost_usd: 0.0,
                        duration_ms,
                        started_at: if start_ns > 0 {
                            Some(nanos_to_dt(start_ns))
                        } else {
                            None
                        },
                        token_ids: None,
                        logprobs: None,
                        loss_mask: None,
                        metadata: attrs,
                    },
                });
            }
        }
    }

    let mut runs = Vec::with_capacity(by_trace.len());
    for (trace_id, (service, model, _seen, mut raw_spans)) in by_trace {
        // Root spans sort before child spans when timestamps tie
        raw_spans.sort_by_key(|s| (s.start_ns, s.is_child));
        let started_at = raw_spans.first().and_then(|s| s.step.started_at);

        // Derive run status from root span(s) when present; otherwise fallback to last span
        let root_spans: Vec<&RawSpan> = raw_spans.iter().filter(|s| !s.is_child).collect();
        let run_status = if !root_spans.is_empty() {
            if root_spans.iter().any(|s| s.step.status == RunStatus::Error) {
                Some(RunStatus::Error)
            } else {
                Some(RunStatus::Ok)
            }
        } else {
            None
        };

        let steps: Vec<StepInput> = raw_spans
            .into_iter()
            .enumerate()
            .map(|(i, mut rs)| {
                rs.step.step_index = i as u32;
                rs.step
            })
            .collect();
        let name = steps
            .first()
            .map(|s| s.name.clone())
            .unwrap_or_else(|| trace_id.clone());

        runs.push(IngestRunRequest {
            run_id: Some(format!("otlp_{trace_id}")),
            project: service,
            dataset: Some("otlp".into()),
            task_id: None,
            name: Some(name),
            model,
            status: run_status,
            reward: None,
            parent_run_id: None,
            fork_step: None,
            tags: BTreeMap::from([("source".into(), "otlp".into())]),
            metadata: BTreeMap::new(),
            started_at,
            steps,
        });
    }
    Ok(runs)
}

impl RolloutStore {
    /// Ingest OTLP trace batches with merge semantics: if a trace (`otlp_<traceId>`) already exists
    /// from an earlier OTLP batch, append only new unseen `span_id`s instead of wiping earlier spans!
    pub fn ingest_otlp_runs(
        &self,
        runs: Vec<IngestRunRequest>,
        mode: RedactMode,
    ) -> Result<Vec<RunSummary>> {
        let mut summaries = Vec::with_capacity(runs.len());
        for run in runs {
            let Some(ref rid) = run.run_id else {
                summaries.push(self.ingest_run_with_redact(run, mode)?);
                continue;
            };
            let existing_spans: Option<HashSet<String>> = {
                let conn = self.conn.lock();
                let exists: bool = conn.query_row(
                    "SELECT EXISTS(SELECT 1 FROM runs WHERE run_id = ?1)",
                    params![rid],
                    |r| r.get(0),
                )?;
                if exists {
                    let mut stmt = conn.prepare("SELECT span_id FROM steps WHERE run_id = ?1")?;
                    let sids = stmt
                        .query_map(params![rid], |r| r.get::<_, String>(0))?
                        .collect::<std::result::Result<HashSet<_>, _>>()?;
                    Some(sids)
                } else {
                    None
                }
            };

            if let Some(mut seen) = existing_spans {
                for step in run.steps {
                    if let Some(ref sid) = step.span_id {
                        if !seen.insert(sid.clone()) {
                            continue;
                        }
                    }
                    self.append_step_with_redact(rid, &run.project, step, mode, true)?;
                }
                // Preserve root span error status if a root span in this batch reported ERROR
                if run.status == Some(RunStatus::Error) {
                    let conn = self.conn.lock();
                    let _ = conn.execute(
                        "UPDATE runs SET status = 'ERROR' WHERE run_id = ?1",
                        params![rid],
                    );
                }
                summaries.push(self.get_run_detail(rid)?.run);
            } else {
                summaries.push(self.ingest_run_with_redact(run, mode)?);
            }
        }
        Ok(summaries)
    }
}

// =======================================
// 2. Harbor / Inspect `.eval` & ATIF Auto-Detector
// =======================================

fn parse_inspect_eval(val: &Value) -> Option<Vec<IngestRunRequest>> {
    let samples = val.get("samples")?.as_array()?;
    let has_eval_hdr = val.get("eval").and_then(|v| v.as_object()).is_some();
    let samples_look_like_eval = !samples.is_empty()
        && samples.iter().all(|s| {
            s.is_object()
                && (s.get("messages").is_some()
                    || s.get("scores").is_some()
                    || s.get("target").is_some())
        });
    if !has_eval_hdr && !samples_look_like_eval {
        return None;
    }

    let dataset = val
        .pointer("/eval/task")
        .and_then(|v| v.as_str())
        .or_else(|| val.pointer("/eval/dataset/name").and_then(|v| v.as_str()))
        .unwrap_or("inspect_eval")
        .to_string();
    let eval_model = val
        .pointer("/eval/model")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let mut runs = Vec::with_capacity(samples.len());
    for (si, s) in samples.iter().enumerate() {
        let task_id = s
            .get("id")
            .map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))
            .unwrap_or_else(|| format!("sample_{si}"));
        let epoch = s.get("epoch").and_then(|v| v.as_u64()).unwrap_or(1);
        let run_id = format!("eval_{dataset}_{task_id}_e{epoch}");

        // Extract score / reward from `scores` object (numeric, bool, or "C"/"PASS"/"0.75")
        let mut reward: Option<f64> = None;
        if let Some(scores) = s.get("scores").and_then(|v| v.as_object()) {
            for sc in scores.values() {
                if let Some(v) = sc.get("value") {
                    if let Some(f) = v.as_f64() {
                        reward = Some(f);
                        break;
                    } else if let Some(b) = v.as_bool() {
                        reward = Some(if b { 1.0 } else { 0.0 });
                        break;
                    } else if let Some(st) = v.as_str() {
                        if let Ok(parsed) = st.trim().parse::<f64>() {
                            if parsed.is_finite() {
                                reward = Some(parsed);
                                break;
                            }
                        }
                        reward = Some(match st.trim().to_ascii_uppercase().as_str() {
                            "C" | "CORRECT" | "PASS" | "TRUE" => 1.0,
                            _ => 0.0,
                        });
                        break;
                    }
                }
            }
        }

        let mut history: Vec<Message> = Vec::new();
        let mut steps: Vec<StepInput> = Vec::new();
        let mut step_idx = 0u32;

        if let Some(msgs) = s.get("messages").and_then(|v| v.as_array()) {
            for m in msgs {
                let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                let content = match m.get("content") {
                    Some(Value::String(t)) => t.clone(),
                    Some(Value::Array(arr)) => arr
                        .iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => String::new(),
                };
                if role == "assistant" {
                    let tool_calls: Vec<ToolCall> = m
                        .get("tool_calls")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .enumerate()
                                .map(|(ti, tc)| {
                                    let raw_args = tc
                                        .get("arguments")
                                        .or_else(|| tc.pointer("/function/arguments"))
                                        .cloned()
                                        .unwrap_or_else(|| json!({}));
                                    let arguments = match raw_args {
                                        Value::String(ref s) => {
                                            serde_json::from_str(s).unwrap_or_else(|_| json!({ "raw": s }))
                                        }
                                        other => other,
                                    };
                                    ToolCall {
                                        id: tc
                                            .get("id")
                                            .and_then(|v| v.as_str())
                                            .map(str::to_string)
                                            .unwrap_or_else(|| format!("tc_{ti}")),
                                        name: tc
                                            .get("function")
                                            .and_then(|v| v.as_str())
                                            .or_else(|| {
                                                tc.pointer("/function/name").and_then(|v| v.as_str())
                                            })
                                            .unwrap_or("tool")
                                            .into(),
                                        arguments,
                                    }
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    steps.push(StepInput {
                        span_id: None,
                        parent_span_id: None,
                        step_index: step_idx,
                        kind: StepKind::Llm,
                        name: format!("llm.turn_{step_idx}"),
                        status: RunStatus::Ok,
                        model: eval_model.clone(),
                        tool_name: None,
                        input_messages: history.clone(),
                        tools_schema: None,
                        input_text: None,
                        output_text: if content.is_empty() {
                            None
                        } else {
                            Some(content.clone())
                        },
                        tool_calls: tool_calls.clone(),
                        error_message: None,
                        input_tokens: 0,
                        output_tokens: 0,
                        cached_tokens: 0,
                        cost_usd: 0.0,
                        duration_ms: 0,
                        started_at: None,
                        token_ids: None,
                        logprobs: None,
                        loss_mask: None,
                        metadata: BTreeMap::new(),
                    });
                    step_idx += 1;
                    history.push(Message {
                        role: "assistant".into(),
                        content,
                        name: None,
                        tool_call_id: None,
                        tool_calls,
                    });
                } else if role == "tool" {
                    let tname = m
                        .get("function")
                        .or_else(|| m.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("tool")
                        .to_string();
                    let tool_call_id = m
                        .get("tool_call_id")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let err = m
                        .get("error")
                        .and_then(|e| {
                            e.get("message")
                                .and_then(|v| v.as_str())
                                .or_else(|| e.as_str())
                        })
                        .map(str::to_string);
                    steps.push(StepInput {
                        span_id: None,
                        parent_span_id: None,
                        step_index: step_idx,
                        kind: StepKind::Tool,
                        name: tname.clone(),
                        status: if err.is_some() {
                            RunStatus::Error
                        } else {
                            RunStatus::Ok
                        },
                        model: None,
                        tool_name: Some(tname.clone()),
                        input_messages: vec![],
                        tools_schema: None,
                        input_text: None,
                        output_text: Some(content.clone()),
                        tool_calls: vec![],
                        error_message: err,
                        input_tokens: 0,
                        output_tokens: 0,
                        cached_tokens: 0,
                        cost_usd: 0.0,
                        duration_ms: 0,
                        started_at: None,
                        token_ids: None,
                        logprobs: None,
                        loss_mask: None,
                        metadata: BTreeMap::new(),
                    });
                    step_idx += 1;
                    history.push(Message {
                        role: "tool".into(),
                        content,
                        name: Some(tname),
                        tool_call_id,
                        tool_calls: vec![],
                    });
                } else {
                    history.push(Message {
                        role: role.to_string(),
                        content,
                        name: None,
                        tool_call_id: None,
                        tool_calls: vec![],
                    });
                }
            }
        }

        let status = match reward {
            Some(r) if r >= 0.5 => RunStatus::Ok,
            Some(_) => RunStatus::Error,
            None => RunStatus::Ok,
        };

        runs.push(IngestRunRequest {
            run_id: Some(run_id),
            project: "harbor-eval".into(),
            dataset: Some(dataset.clone()),
            task_id: Some(task_id.clone()),
            name: Some(format!("{dataset}::{task_id}")),
            model: eval_model.clone(),
            status: Some(status),
            reward,
            parent_run_id: None,
            fork_step: None,
            tags: BTreeMap::from([("source".into(), "inspect_eval".into())]),
            metadata: BTreeMap::new(),
            started_at: None,
            steps,
        });
    }
    Some(runs)
}

fn value_to_text(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Object(map) => {
            if let Some(arr) = map.get("results").and_then(|r| r.as_array()) {
                let parts: Vec<String> = arr
                    .iter()
                    .filter_map(|item| {
                        item.get("content")
                            .and_then(|c| c.as_str())
                            .map(str::to_string)
                            .or_else(|| serde_json::to_string(item).ok())
                    })
                    .collect();
                if !parts.is_empty() {
                    return Some(parts.join("\n"));
                }
            }
            serde_json::to_string(v).ok()
        }
        other => serde_json::to_string(other).ok(),
    }
}

fn parse_atif_object(val: &Value) -> Option<IngestRunRequest> {
    let steps_arr = val.get("steps")?.as_array()?;
    if val.get("trajectory_id").is_none()
        && val.get("session_id").is_none()
        && val.get("schema_version").is_none()
    {
        return None;
    }
    let run_id = val
        .get("trajectory_id")
        .or_else(|| val.get("session_id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let model = val
        .pointer("/agent/model_name")
        .or_else(|| val.get("model"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let reward = val
        .pointer("/final_metrics/reward")
        .or_else(|| val.get("reward"))
        .and_then(|v| v.as_f64());
    let task_id = val.get("task_id").and_then(|v| v.as_str()).map(str::to_string);

    let mut steps = Vec::with_capacity(steps_arr.len());
    for (idx, st) in steps_arr.iter().enumerate() {
        let source = st.get("source").and_then(|v| v.as_str()).unwrap_or("agent");
        let message = st
            .get("message")
            .or_else(|| st.get("thought"))
            .or_else(|| st.get("observation"))
            .and_then(value_to_text);
        let kind = match source.to_ascii_lowercase().as_str() {
            "agent" | "assistant" => StepKind::Llm,
            "tool" | "environment" | "env" => StepKind::Tool,
            _ => StepKind::Agent,
        };
        let tool_calls: Vec<ToolCall> = st
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .enumerate()
                    .map(|(ti, tc)| ToolCall {
                        id: tc
                            .get("tool_call_id")
                            .or_else(|| tc.get("id"))
                            .and_then(|v| v.as_str())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("atif_tc_{ti}")),
                        name: tc
                            .get("function_name")
                            .or_else(|| tc.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("tool")
                            .into(),
                        arguments: tc
                            .get("arguments")
                            .cloned()
                            .unwrap_or_else(|| json!({})),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let tool_name = tool_calls
            .first()
            .map(|tc| tc.name.clone())
            .or_else(|| st.get("tool_name").and_then(|v| v.as_str()).map(str::to_string));

        let in_tok = st
            .pointer("/metrics/prompt_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
            .unwrap_or(0);
        let out_tok = st
            .pointer("/metrics/completion_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
            .unwrap_or(0);
        let cached_tok = st
            .pointer("/metrics/cached_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
            .unwrap_or(0);

        steps.push(StepInput {
            span_id: None,
            parent_span_id: None,
            step_index: u32::try_from(idx).unwrap_or(u32::MAX),
            kind,
            name: tool_name
                .clone()
                .unwrap_or_else(|| format!("atif.{source}.{idx}")),
            status: RunStatus::Ok,
            model: if kind == StepKind::Llm {
                model.clone()
            } else {
                None
            },
            tool_name,
            input_messages: vec![],
            tools_schema: None,
            input_text: None,
            output_text: message,
            tool_calls,
            error_message: None,
            input_tokens: in_tok,
            output_tokens: out_tok,
            cached_tokens: cached_tok,
            cost_usd: st
                .pointer("/metrics/cost_usd")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0),
            duration_ms: 0,
            started_at: None,
            token_ids: None,
            logprobs: None,
            loss_mask: None,
            metadata: BTreeMap::new(),
        });
    }

    Some(IngestRunRequest {
        run_id,
        project: "atif".into(),
        dataset: val
            .get("dataset")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        task_id,
        name: val.get("name").and_then(|v| v.as_str()).map(str::to_string),
        model,
        status: reward.map(|r| {
            if r >= 0.5 {
                RunStatus::Ok
            } else {
                RunStatus::Error
            }
        }),
        reward,
        parent_run_id: None,
        fork_step: None,
        tags: BTreeMap::from([("source".into(), "atif".into())]),
        metadata: BTreeMap::new(),
        started_at: None,
        steps,
    })
}

fn looks_like_native_run(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    obj.contains_key("steps")
        || obj.contains_key("run_id")
        || obj.contains_key("project")
}

/// Auto-detect and parse RolloutDB native JSON/JSONL, OTLP JSON, Harbor/Inspect `.eval`, or ATIF.
pub fn parse_auto_format(content: &str) -> Result<Vec<IngestRunRequest>> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    // Try single JSON document first (object or array)
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if val.get("resourceSpans").is_some() {
            return parse_otlp_traces_json(&val);
        }
        if let Some(eval_runs) = parse_inspect_eval(&val) {
            return Ok(eval_runs);
        }
        if let Some(atif_run) = parse_atif_object(&val) {
            return Ok(vec![atif_run]);
        }
        if let Some(arr) = val.as_array() {
            if arr.is_empty() {
                return Ok(Vec::new());
            }
            if arr.iter().all(looks_like_native_run) {
                if let Ok(native_list) = serde_json::from_value::<Vec<IngestRunRequest>>(val.clone())
                {
                    return Ok(native_list);
                }
            }
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                if item.get("resourceSpans").is_some() {
                    out.extend(parse_otlp_traces_json(item)?);
                } else if let Some(ev) = parse_inspect_eval(item) {
                    out.extend(ev);
                } else if let Some(r) = parse_atif_object(item) {
                    out.push(r);
                } else if looks_like_native_run(item) {
                    let native: IngestRunRequest =
                        serde_json::from_value(item.clone()).map_err(|e| {
                            RolloutError::InvalidInput(format!(
                                "Unrecognized trajectory object at array index {idx}: {e}"
                            ))
                        })?;
                    out.push(native);
                } else {
                    return Err(RolloutError::InvalidInput(format!(
                        "Unrecognized JSON trajectory element at index {idx} (expected native RolloutDB, OTLP, Inspect .eval, or ATIF)"
                    )));
                }
            }
            return Ok(out);
        }
        if looks_like_native_run(&val) {
            let native: IngestRunRequest = serde_json::from_value(val).map_err(|e| {
                RolloutError::InvalidInput(format!("Invalid native RolloutDB trajectory JSON: {e}"))
            })?;
            return Ok(vec![native]);
        }
        return Err(RolloutError::InvalidInput(
            "Unrecognized JSON trajectory format (expected native RolloutDB, OTLP, Inspect .eval, or ATIF)".into(),
        ));
    }

    // Fall back to line-delimited JSONL (supporting native RolloutDB, ATIF, Inspect, or OTLP per line)
    let mut out = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(l).map_err(|e| {
            RolloutError::InvalidInput(format!("JSONL parse error on line {}: {e}", idx + 1))
        })?;
        if val.get("resourceSpans").is_some() {
            out.extend(parse_otlp_traces_json(&val)?);
        } else if let Some(eval_runs) = parse_inspect_eval(&val) {
            out.extend(eval_runs);
        } else if let Some(atif) = parse_atif_object(&val) {
            out.push(atif);
        } else if looks_like_native_run(&val) {
            let native: IngestRunRequest = serde_json::from_value(val).map_err(|e| {
                RolloutError::InvalidInput(format!(
                    "Unrecognized trajectory object on line {}: {e}",
                    idx + 1
                ))
            })?;
            out.push(native);
        } else {
            return Err(RolloutError::InvalidInput(format!(
                "Unrecognized trajectory object on line {}",
                idx + 1
            )));
        }
    }
    Ok(out)
}

// =======================================
// 3. Apache Parquet Round-Trip Importer
// =======================================

fn col_str(batch: &arrow_array::RecordBatch, name: &str, row: usize) -> Option<String> {
    let idx = batch.schema().index_of(name).ok()?;
    let col = batch.column(idx);
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row).to_string());
    }
    None
}

fn col_u32(batch: &arrow_array::RecordBatch, name: &str, row: usize) -> Option<u32> {
    let idx = batch.schema().index_of(name).ok()?;
    let col = batch.column(idx);
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        return u32::try_from(a.value(row)).ok();
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return u32::try_from(a.value(row)).ok();
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
        return u32::try_from(a.value(row)).ok();
    }
    None
}

fn col_u64(batch: &arrow_array::RecordBatch, name: &str, row: usize) -> Option<u64> {
    let idx = batch.schema().index_of(name).ok()?;
    let col = batch.column(idx);
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return u64::try_from(a.value(row)).ok();
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
        return Some(a.value(row) as u64);
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        return u64::try_from(a.value(row)).ok();
    }
    None
}

fn col_f64(batch: &arrow_array::RecordBatch, name: &str, row: usize) -> Option<f64> {
    let idx = batch.schema().index_of(name).ok()?;
    let col = batch.column(idx);
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        return Some(a.value(row) as f64);
    }
    None
}

fn parse_opt_json_col<T: serde::de::DeserializeOwned>(
    batch: &arrow_array::RecordBatch,
    col_name: &str,
    row: usize,
) -> Result<Option<T>> {
    match col_str(batch, col_name, row) {
        None => Ok(None),
        Some(raw) if raw.trim().is_empty() => Ok(None),
        Some(raw) => serde_json::from_str::<T>(&raw)
            .map(Some)
            .map_err(|e| RolloutError::Codec(format!("corrupt JSON in Parquet column '{col_name}' row {row}: {e}"))),
    }
}

/// Round-trip import from exported `runs.parquet` + `steps.parquet` back into `RolloutStore`,
/// preserving `input_messages`, `tools_schema`, `tags`, `metadata`, and exact RL tensors.
pub fn import_parquet_dir<P: AsRef<Path>>(
    store: &RolloutStore,
    runs_path: P,
    steps_path: P,
    redact_mode: RedactMode,
) -> Result<usize> {
    let mut steps_by_run: BTreeMap<String, Vec<StepInput>> = BTreeMap::new();
    let mut total_steps_loaded = 0usize;

    if steps_path.as_ref().exists() && steps_path.as_ref() != runs_path.as_ref() {
        let s_builder = ParquetRecordBatchReaderBuilder::try_new(File::open(steps_path.as_ref())?)
            .map_err(|e| RolloutError::Codec(format!("open steps.parquet failed: {e}")))?;
        if s_builder.schema().index_of("run_id").is_err() {
            return Err(RolloutError::InvalidInput(
                "steps.parquet missing required 'run_id' column".into(),
            ));
        }
        let s_reader = s_builder
            .build()
            .map_err(|e| RolloutError::Codec(format!("build steps.parquet reader failed: {e}")))?;

        for batch_res in s_reader {
            let batch = batch_res.map_err(|e| {
                RolloutError::Codec(format!("read steps.parquet batch failed: {e}"))
            })?;
            total_steps_loaded = total_steps_loaded.saturating_add(batch.num_rows());
            if total_steps_loaded > MAX_PARQUET_STEPS {
                return Err(RolloutError::InvalidInput(format!(
                    "steps.parquet exceeds row safety cap ({MAX_PARQUET_STEPS} steps)"
                )));
            }
            for r in 0..batch.num_rows() {
                let Some(run_id) = col_str(&batch, "run_id", r) else {
                    continue;
                };
                let input_messages: Vec<Message> =
                    parse_opt_json_col(&batch, "input_messages_json", r)?.unwrap_or_default();
                let tools_schema: Option<Value> =
                    parse_opt_json_col(&batch, "tools_schema_json", r)?;
                let tool_calls: Vec<ToolCall> =
                    parse_opt_json_col(&batch, "tool_calls_json", r)?.unwrap_or_default();
                let token_ids: Option<Vec<u32>> =
                    parse_opt_json_col(&batch, "token_ids_json", r)?;
                let logprobs: Option<Vec<f32>> =
                    parse_opt_json_col(&batch, "logprobs_json", r)?;
                let loss_mask: Option<Vec<bool>> =
                    parse_opt_json_col(&batch, "loss_mask_json", r)?;
                let metadata: BTreeMap<String, Value> =
                    parse_opt_json_col(&batch, "metadata_json", r)?.unwrap_or_default();
                let started_at = col_str(&batch, "started_at", r)
                    .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
                    .map(|d| d.with_timezone(&Utc));

                let step = StepInput {
                    span_id: col_str(&batch, "span_id", r),
                    parent_span_id: col_str(&batch, "parent_span_id", r),
                    step_index: col_u32(&batch, "step_index", r).unwrap_or(0),
                    kind: StepKind::from_str_lossy(
                        &col_str(&batch, "kind", r).unwrap_or_else(|| "TOOL".into()),
                    ),
                    name: col_str(&batch, "name", r).unwrap_or_else(|| "step".into()),
                    status: RunStatus::from_str_lossy(
                        &col_str(&batch, "status", r).unwrap_or_else(|| "OK".into()),
                    ),
                    model: col_str(&batch, "model", r),
                    tool_name: col_str(&batch, "tool_name", r),
                    input_messages,
                    tools_schema,
                    input_text: col_str(&batch, "input_text", r),
                    output_text: col_str(&batch, "output_text", r),
                    tool_calls,
                    error_message: col_str(&batch, "error_message", r),
                    input_tokens: col_u32(&batch, "input_tokens", r).unwrap_or(0),
                    output_tokens: col_u32(&batch, "output_tokens", r).unwrap_or(0),
                    cached_tokens: col_u32(&batch, "cached_tokens", r).unwrap_or(0),
                    cost_usd: col_f64(&batch, "cost_usd", r).unwrap_or(0.0),
                    duration_ms: col_u64(&batch, "duration_ms", r).unwrap_or(0),
                    started_at,
                    token_ids,
                    logprobs,
                    loss_mask,
                    metadata,
                };
                steps_by_run.entry(run_id).or_default().push(step);
            }
        }
    }

    for steps in steps_by_run.values_mut() {
        steps.sort_by_key(|s| s.step_index);
    }

    let r_builder = ParquetRecordBatchReaderBuilder::try_new(File::open(runs_path.as_ref())?)
        .map_err(|e| RolloutError::Codec(format!("open runs.parquet failed: {e}")))?;
    if r_builder.schema().index_of("run_id").is_err() {
        return Err(RolloutError::InvalidInput(
            "runs.parquet missing required 'run_id' column".into(),
        ));
    }
    let r_reader = r_builder
        .build()
        .map_err(|e| RolloutError::Codec(format!("build runs.parquet reader failed: {e}")))?;

    let mut reqs = Vec::new();
    let mut seen_runs = HashSet::new();
    for batch_res in r_reader {
        let batch = batch_res
            .map_err(|e| RolloutError::Codec(format!("read runs.parquet batch failed: {e}")))?;
        if reqs.len().saturating_add(batch.num_rows()) > MAX_PARQUET_RUNS {
            return Err(RolloutError::InvalidInput(format!(
                "runs.parquet exceeds row safety cap ({MAX_PARQUET_RUNS} runs)"
            )));
        }
        for r in 0..batch.num_rows() {
            let Some(run_id) = col_str(&batch, "run_id", r) else {
                continue;
            };
            if !seen_runs.insert(run_id.clone()) {
                return Err(RolloutError::InvalidInput(format!(
                    "duplicate run_id '{run_id}' in runs.parquet"
                )));
            }
            let steps = steps_by_run.remove(&run_id).unwrap_or_default();
            let started_at = col_str(&batch, "started_at", r)
                .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
                .map(|d| d.with_timezone(&Utc));
            let tags: BTreeMap<String, String> =
                parse_opt_json_col(&batch, "tags_json", r)?.unwrap_or_default();
            let metadata: BTreeMap<String, Value> =
                parse_opt_json_col(&batch, "metadata_json", r)?.unwrap_or_default();
            reqs.push(IngestRunRequest {
                run_id: Some(run_id),
                project: col_str(&batch, "project", r).unwrap_or_else(|| "default".into()),
                dataset: col_str(&batch, "dataset", r),
                task_id: col_str(&batch, "task_id", r),
                name: col_str(&batch, "name", r),
                model: col_str(&batch, "model", r),
                status: col_str(&batch, "status", r).map(|s| RunStatus::from_str_lossy(&s)),
                reward: col_f64(&batch, "reward", r),
                parent_run_id: col_str(&batch, "parent_run_id", r),
                fork_step: col_u32(&batch, "fork_step", r),
                tags,
                metadata,
                started_at,
                steps,
            });
        }
    }

    let count = reqs.len();
    store.ingest_runs_batch_with_redact(reqs, redact_mode)?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::RunFilter;
    use tempfile::tempdir;

    #[test]
    fn imports_otlp_multi_batch_inspect_eval_atif_and_full_parquet_round_trip() {
        let store = RolloutStore::open_in_memory().unwrap();

        // 1. OTLP gen_ai.* JSON split across TWO batches with string STATUS_CODE_ERROR + span events
        let otlp_batch1 = json!({
            "resourceSpans": [{
                "resource": { "attributes": [{ "key": "service.name", "value": { "stringValue": "my-agent" } }] },
                "scopeSpans": [{
                    "spans": [{
                        "traceId": "abc123",
                        "spanId": "root1",
                        "name": "agent.solve",
                        "startTimeUnixNano": "1735290000000000000",
                        "endTimeUnixNano": "1735290002000000000",
                        "status": { "code": "STATUS_CODE_ERROR", "message": "Root failure" },
                        "attributes": [{ "key": "gen_ai.operation.name", "value": { "stringValue": "invoke_agent" } }]
                    }]
                }]
            }]
        });
        let otlp_batch2 = json!({
            "resourceSpans": [{
                "resource": { "attributes": [{ "key": "service.name", "value": { "stringValue": "my-agent" } }] },
                "scopeSpans": [{
                    "spans": [{
                        "traceId": "abc123",
                        "spanId": "llm1",
                        "parentSpanId": "root1",
                        "name": "chat gpt-4o",
                        "startTimeUnixNano": "1735290000100000000",
                        "endTimeUnixNano": "1735290000900000000",
                        "attributes": [
                            { "key": "gen_ai.request.model", "value": { "stringValue": "gpt-4o" } },
                            { "key": "gen_ai.usage.input_tokens", "value": { "intValue": "512" } },
                            { "key": "gen_ai.usage.output_tokens", "value": { "intValue": "64" } },
                            { "key": "gen_ai.usage.cache_read_input_tokens", "value": { "intValue": "400" } }
                        ],
                        "events": [
                            { "name": "gen_ai.user.message", "attributes": [{ "key": "content", "value": { "stringValue": "Fix bug for alice@corp.io" } }] },
                            { "name": "gen_ai.assistant.message", "attributes": [{ "key": "content", "value": { "stringValue": "Calling bash" } }] }
                        ]
                    }]
                }]
            }]
        });
        let b1 = parse_auto_format(&otlp_batch1.to_string()).unwrap();
        let b2 = parse_auto_format(&otlp_batch2.to_string()).unwrap();
        assert_eq!(b2[0].steps[0].parent_span_id.as_deref(), Some("otlp_abc123_root1"));
        assert_eq!(b1[0].status, Some(RunStatus::Error));
        store.ingest_otlp_runs(b1, RedactMode::Redact).unwrap();
        store.ingest_otlp_runs(b2, RedactMode::Redact).unwrap();

        let otlp_detail = store.get_run_detail("otlp_abc123").unwrap();
        assert_eq!(otlp_detail.steps.len(), 2, "multi-batch OTLP must merge spans without wiping batch 1");
        assert!(!otlp_detail.steps[1].input_messages[0].content.contains("alice@corp.io"));

        // 2. Harbor / Inspect .eval JSON (with bool/numeric scores & OpenAI-style /function/arguments)
        let eval_doc = json!({
            "eval": { "task": "swe_mini", "model": "claude-sonnet-4" },
            "samples": [{
                "id": "prob_1",
                "epoch": 1,
                "scores": { "accuracy": { "value": "0.85" } },
                "messages": [
                    { "role": "user", "content": "Solve prob_1" },
                    { "role": "assistant", "content": "Running pytest", "tool_calls": [{ "id": "t1", "function": { "name": "pytest", "arguments": "{\"k\":\"v\"}" } }] },
                    { "role": "tool", "function": "pytest", "tool_call_id": "t1", "content": "10 passed" }
                ]
            }]
        });
        let eval_runs = parse_auto_format(&eval_doc.to_string()).unwrap();
        assert_eq!(eval_runs.len(), 1);
        assert_eq!(eval_runs[0].reward, Some(0.85));
        assert_eq!(eval_runs[0].steps.len(), 2);
        assert_eq!(eval_runs[0].steps[0].tool_calls[0].arguments, json!({"k": "v"}));

        // 3. ATIF JSON with object observation & tool_calls
        let atif = json!({
            "schema_version": "ATIF-v1.0",
            "trajectory_id": "atif_run_1",
            "agent": { "model_name": "qwen3-8b" },
            "final_metrics": { "reward": 1.0 },
            "steps": [
                { "source": "agent", "message": "Inspecting repo", "tool_calls": [{ "tool_call_id": "c1", "function_name": "bash", "arguments": {"cmd": "ls"} }], "metrics": { "prompt_tokens": 100, "completion_tokens": 20 } },
                { "source": "tool", "tool_name": "bash", "observation": { "results": [{ "content": "ok_from_obj" }] } }
            ]
        });
        let atif_runs = parse_auto_format(&atif.to_string()).unwrap();
        assert_eq!(atif_runs.len(), 1);
        assert_eq!(atif_runs[0].steps[1].output_text.as_deref(), Some("ok_from_obj"));
        assert_eq!(atif_runs[0].steps[0].tool_calls.len(), 1);

        // Unrecognized JSON fails clearly
        assert!(parse_auto_format(r#"{"hello": "world"}"#).is_err());

        // Ingest eval + atif, export to Parquet, then round-trip import into fresh store and verify full fidelity!
        store.ingest_runs_batch(eval_runs).unwrap();
        store.ingest_runs_batch(atif_runs).unwrap();

        let dir = tempdir().unwrap();
        let rp = dir.path().join("runs.parquet");
        let sp = dir.path().join("steps.parquet");
        store.export_parquet(&RunFilter::default(), &rp, &sp).unwrap();

        let store2 = RolloutStore::open_in_memory().unwrap();
        let imported = import_parquet_dir(&store2, &rp, &sp, RedactMode::Off).unwrap();
        assert_eq!(imported, 3);
        assert_eq!(store2.storage_stats().unwrap().total_steps, 6);

        // Verify input_messages + tags survived Parquet round-trip intact!
        let rt_eval = store2.get_run_detail("eval_swe_mini_prob_1_e1").unwrap();
        assert_eq!(rt_eval.steps[0].input_messages.len(), 1);
        assert_eq!(rt_eval.steps[0].input_messages[0].content, "Solve prob_1");
        assert_eq!(rt_eval.run.tags.get("source").map(String::as_str), Some("inspect_eval"));
    }
}
