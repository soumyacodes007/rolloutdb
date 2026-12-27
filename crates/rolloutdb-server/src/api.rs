use crate::AppState;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream::Stream;
use rolloutdb_core::{
    IngestRunRequest, RlExportOptions, RolloutError, RolloutStore, RunFilter, RunStatus, StepInput,
};
use rolloutdb_redact::RedactMode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;

pub struct ApiError(pub RolloutError);

impl From<RolloutError> for ApiError {
    fn from(e: RolloutError) -> Self {
        ApiError(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, code) = match &self.0 {
            RolloutError::NotFound(_) => (StatusCode::NOT_FOUND, "not_found"),
            RolloutError::InvalidInput(_) | RolloutError::QueryParse(_) => {
                (StatusCode::BAD_REQUEST, "bad_request")
            }
            RolloutError::UnsafeQuery(_) | RolloutError::QueryRejected(_) => {
                (StatusCode::FORBIDDEN, "query_rejected")
            }
            RolloutError::Json(_) => (StatusCode::BAD_REQUEST, "json_error"),
            RolloutError::Codec(_) | RolloutError::Db(_) | RolloutError::Io(_) => {
                (StatusCode::INTERNAL_SERVER_ERROR, "internal_error")
            }
        };
        (
            status,
            Json(json!({
                "error": {
                    "code": code,
                    "message": self.0.to_string()
                }
            })),
        )
            .into_response()
    }
}

pub async fn run_blocking<F, T>(store: Arc<RolloutStore>, f: F) -> Result<T, ApiError>
where
    F: FnOnce(&RolloutStore) -> rolloutdb_core::Result<T> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(move || f(&store))
        .await
        .map_err(|e| ApiError(RolloutError::Io(std::io::Error::other(e.to_string()))))?
        .map_err(ApiError)
}

pub async fn health() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "rolloutdb",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

pub async fn get_stats(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let (storage, cache) = run_blocking(state.store.clone(), |s| {
        let st = s.storage_stats()?;
        let ca = s.fleet_cache_summary(200)?;
        Ok((st, ca))
    })
    .await?;
    Ok(Json(json!({
        "storage": storage,
        "cache": cache,
    })))
}

#[derive(Debug, Deserialize)]
pub struct ListRunsQuery {
    pub project: Option<String>,
    pub dataset: Option<String>,
    pub task_id: Option<String>,
    pub status: Option<String>,
    pub model: Option<String>,
    pub tool: Option<String>,
    pub search: Option<String>,
    pub min_reward: Option<f64>,
    pub max_reward: Option<f64>,
    pub limit: Option<u32>,
    pub offset: Option<u32>,
}

pub async fn list_runs(
    State(state): State<AppState>,
    Query(q): Query<ListRunsQuery>,
) -> Result<Json<Value>, ApiError> {
    let filter = RunFilter {
        project: q.project.filter(|s| !s.is_empty()),
        dataset: q.dataset.filter(|s| !s.is_empty()),
        task_id: q.task_id.filter(|s| !s.is_empty()),
        status: q
            .status
            .filter(|s| !s.is_empty())
            .map(|s| RunStatus::from_str_lossy(&s)),
        model: q.model.filter(|s| !s.is_empty()),
        tool_name: q.tool.filter(|s| !s.is_empty()),
        search: q.search.filter(|s| !s.is_empty()),
        min_reward: q.min_reward,
        max_reward: q.max_reward,
        limit: q.limit,
        offset: q.offset,
    };
    let runs = run_blocking(state.store.clone(), move |s| s.list_runs(&filter)).await?;
    Ok(Json(json!({ "runs": runs, "count": runs.len() })))
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum IngestPayload {
    Single(Box<IngestRunRequest>),
    Batch(Vec<IngestRunRequest>),
}

/// Resolve effective redaction mode for a request:
/// - Server's configured `server_floor` acts as a monotonic security floor (`Off < Audit < Redact`):
///   untrusted HTTP clients may ESCALATE (e.g. `audit -> redact`), NEVER downgrade!
/// - Unrecognized `x-rolloutdb-redact` header values fail loudly with `400 Bad Request`.
pub fn resolve_redact_mode(
    headers: &HeaderMap,
    server_floor: RedactMode,
) -> Result<RedactMode, RolloutError> {
    let Some(raw) = headers.get("x-rolloutdb-redact") else {
        return Ok(server_floor);
    };
    let s = raw
        .to_str()
        .map_err(|_| RolloutError::InvalidInput("invalid UTF-8 in x-rolloutdb-redact header".into()))?;
    if s.trim().is_empty() {
        return Ok(server_floor);
    }
    let requested = RedactMode::from_str_opt(s).ok_or_else(|| {
        RolloutError::InvalidInput(format!(
            "unrecognized x-rolloutdb-redact value '{s}' (expected off, audit, or redact)"
        ))
    })?;
    Ok(server_floor.max(requested))
}

pub async fn ingest_runs(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<IngestPayload>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let mode = resolve_redact_mode(&headers, state.default_redact_mode)?;
    match payload {
        IngestPayload::Single(req) => {
            let summary = run_blocking(state.store.clone(), move |s| {
                s.ingest_run_with_redact(*req, mode)
            })
            .await?;
            state.emit(
                "run_ingested",
                &summary.run_id,
                format!("Ingested {} ({} steps)", summary.name, summary.step_count),
            );
            Ok((StatusCode::CREATED, Json(json!({ "run": summary, "redact_mode": mode.as_str() }))))
        }
        IngestPayload::Batch(reqs) => {
            let summaries = run_blocking(state.store.clone(), move |s| {
                s.ingest_runs_batch_with_redact(reqs, mode)
            })
            .await?;
            for r in summaries.iter().take(20) {
                state.emit(
                    "run_ingested",
                    &r.run_id,
                    format!("Ingested {} ({} steps)", r.name, r.step_count),
                );
            }
            Ok((
                StatusCode::CREATED,
                Json(json!({ "runs": summaries, "count": summaries.len(), "redact_mode": mode.as_str() })),
            ))
        }
    }
}

pub async fn get_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let detail = run_blocking(state.store.clone(), move |s| s.get_run_detail(&id)).await?;
    Ok(Json(serde_json::to_value(detail).map_err(RolloutError::Json)?))
}

pub async fn delete_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let id_clone = id.clone();
    let deleted = run_blocking(state.store.clone(), move |s| s.delete_run(&id_clone)).await?;
    if !deleted {
        return Err(ApiError(RolloutError::NotFound(format!("run {id}"))));
    }
    state.emit("run_deleted", &id, format!("Deleted run {id}"));
    Ok(Json(json!({ "deleted": true, "run_id": id })))
}

#[derive(Debug, Deserialize)]
pub struct PatchRunBody {
    pub reward: Option<f64>,
    pub status: Option<RunStatus>,
}

pub async fn patch_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(body): Json<PatchRunBody>,
) -> Result<Json<Value>, ApiError> {
    if body.reward.is_none() && body.status.is_none() {
        return Err(ApiError(RolloutError::InvalidInput(
            "PATCH body must specify at least one of 'reward' or 'status'".into(),
        )));
    }
    let id_clone = id.clone();
    let updated = run_blocking(state.store.clone(), move |s| {
        let mut any = false;
        if let Some(r) = body.reward {
            any |= s.update_run_reward(&id_clone, Some(r))?;
        }
        if let Some(st) = body.status {
            any |= s.update_run_status(&id_clone, st)?;
        }
        Ok(any)
    })
    .await?;
    if !updated {
        return Err(ApiError(RolloutError::NotFound(format!("run {id}"))));
    }
    state.emit("run_updated", &id, format!("Updated run {id}"));
    Ok(Json(json!({ "updated": true, "run_id": id })))
}

#[derive(Debug, Deserialize)]
pub struct AppendStepBody {
    #[serde(default = "default_proj")]
    pub project: String,
    #[serde(flatten)]
    pub step: StepInput,
}

fn default_proj() -> String {
    "default".to_string()
}

pub async fn append_step(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<AppendStepBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let mode = resolve_redact_mode(&headers, state.default_redact_mode)?;
    let id_clone = id.clone();
    let (span_id, scrubbed_name) = run_blocking(state.store.clone(), move |s| {
        s.append_step_with_redact(&id_clone, &body.project, body.step, mode, false)
    })
    .await?;
    state.emit(
        "step_appended",
        &id,
        format!("Appended step '{scrubbed_name}' to {id}"),
    );
    Ok((
        StatusCode::CREATED,
        Json(json!({ "span_id": span_id, "run_id": id })),
    ))
}

#[derive(Debug, Deserialize)]
pub struct AddEvalBody {
    pub name: String,
    pub score: f64,
    pub passed: bool,
    pub reason: Option<String>,
}

pub async fn add_eval(
    State(state): State<AppState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<AddEvalBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let mode = resolve_redact_mode(&headers, state.default_redact_mode)?;
    let id_clone = id.clone();
    let rec = run_blocking(state.store.clone(), move |s| {
        s.add_eval_with_redact(&id_clone, &body.name, body.score, body.passed, body.reason, mode)
    })
    .await?;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::to_value(rec).map_err(RolloutError::Json)?),
    ))
}

#[derive(Debug, Deserialize)]
pub struct QueryBody {
    pub query: String,
    pub max_rows: Option<usize>,
}

pub async fn run_query(
    State(state): State<AppState>,
    Json(body): Json<QueryBody>,
) -> Result<Json<Value>, ApiError> {
    let res = run_blocking(state.store.clone(), move |s| {
        s.execute_atql(&body.query, body.max_rows)
    })
    .await?;
    if res.kind == "fork" {
        if let Some(child_id) = res
            .payload
            .as_ref()
            .and_then(|p| p.pointer("/fork/child_run_id"))
            .and_then(|v| v.as_str())
        {
            state.emit("run_forked", child_id, res.summary.clone());
        }
    }
    Ok(Json(serde_json::to_value(res).map_err(RolloutError::Json)?))
}

#[derive(Debug, Deserialize)]
pub struct FtsQuery {
    pub q: String,
    pub limit: Option<u32>,
}

pub async fn search_fts(
    State(state): State<AppState>,
    Query(q): Query<FtsQuery>,
) -> Result<Json<Value>, ApiError> {
    let hits = run_blocking(state.store.clone(), move |s| {
        s.search_steps_fts(&q.q, q.limit.unwrap_or(50))
    })
    .await?;
    Ok(Json(json!({ "hits": hits, "count": hits.len() })))
}

pub async fn search_hybrid_get(
    State(state): State<AppState>,
    Query(q): Query<FtsQuery>,
) -> Result<Json<Value>, ApiError> {
    let hits = run_blocking(state.store.clone(), move |s| {
        s.hybrid_search(&q.q, q.limit.unwrap_or(30), None, None)
    })
    .await?;
    Ok(Json(json!({ "hits": hits, "count": hits.len(), "fusion": "rrf_k60" })))
}

#[derive(Debug, Deserialize)]
pub struct HybridSearchBody {
    #[serde(default)]
    pub query: String,
    pub limit: Option<u32>,
    pub embedding: Option<Vec<f32>>,
    pub source: Option<String>,
}

pub async fn search_hybrid_post(
    State(state): State<AppState>,
    Json(body): Json<HybridSearchBody>,
) -> Result<Json<Value>, ApiError> {
    let hits = run_blocking(state.store.clone(), move |s| {
        s.hybrid_search(
            &body.query,
            body.limit.unwrap_or(30),
            body.embedding.as_deref(),
            body.source.as_deref(),
        )
    })
    .await?;
    Ok(Json(json!({ "hits": hits, "count": hits.len(), "fusion": "rrf_k60" })))
}

#[derive(Debug, Deserialize)]
pub struct UpsertEmbeddingBody {
    pub embedding: Vec<f32>,
    #[serde(default = "default_ext_source")]
    pub source: String,
}

fn default_ext_source() -> String {
    "external".into()
}

pub async fn upsert_embedding(
    State(state): State<AppState>,
    Path(span_id): Path<String>,
    Json(body): Json<UpsertEmbeddingBody>,
) -> Result<Json<Value>, ApiError> {
    let sid = span_id.clone();
    run_blocking(state.store.clone(), move |s| {
        s.upsert_step_embedding(&sid, &body.embedding, &body.source)
    })
    .await?;
    Ok(Json(json!({ "span_id": span_id, "stored": true })))
}

/// OpenTelemetry OTLP/HTTP JSON trace receiver (`POST /v1/traces`, `gen_ai.*` semantic conventions).
/// Merges multi-batch spans belonging to the same `traceId` without wiping earlier batches.
pub async fn otlp_ingest_traces(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let mode = resolve_redact_mode(&headers, state.default_redact_mode)?;
    let summaries = run_blocking(state.store.clone(), move |s| {
        let runs = rolloutdb_core::importers::parse_otlp_traces_json(&payload)?;
        s.ingest_otlp_runs(runs, mode)
    })
    .await?;
    for r in summaries.iter().take(20) {
        state.emit(
            "run_ingested",
            &r.run_id,
            format!("OTLP ingested {} ({} spans)", r.name, r.step_count),
        );
    }
    Ok((
        StatusCode::OK,
        Json(json!({
            "partialSuccess": {},
            "ingested_runs": summaries.len(),
            "run_ids": summaries.iter().map(|r| &r.run_id).collect::<Vec<_>>()
        })),
    ))
}

#[derive(Debug, Deserialize)]
pub struct SeqMatchQuery {
    pub pattern: String,
    pub limit: Option<u32>,
}

pub async fn seq_match(
    State(state): State<AppState>,
    Query(q): Query<SeqMatchQuery>,
) -> Result<Json<Value>, ApiError> {
    let matches = run_blocking(state.store.clone(), move |s| {
        s.seq_match(&q.pattern, q.limit.unwrap_or(100))
    })
    .await?;
    Ok(Json(json!({ "matches": matches, "count": matches.len() })))
}

pub async fn analyze_cache(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let report = run_blocking(state.store.clone(), move |s| s.analyze_cache(&id)).await?;
    Ok(Json(serde_json::to_value(report).map_err(RolloutError::Json)?))
}

pub async fn cache_summary(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let summary = run_blocking(state.store.clone(), |s| s.fleet_cache_summary(200)).await?;
    Ok(Json(serde_json::to_value(summary).map_err(RolloutError::Json)?))
}

#[derive(Debug, Deserialize)]
pub struct DiffQuery {
    pub run_a: String,
    pub run_b: String,
}

pub async fn diff_runs(
    State(state): State<AppState>,
    Query(q): Query<DiffQuery>,
) -> Result<Json<Value>, ApiError> {
    let diff = run_blocking(state.store.clone(), move |s| {
        s.diff_trajectories(&q.run_a, &q.run_b)
    })
    .await?;
    Ok(Json(serde_json::to_value(diff).map_err(RolloutError::Json)?))
}

#[derive(Debug, Deserialize)]
pub struct DivergeQuery {
    pub pass: String,
    pub fail: String,
}

pub async fn diverge_runs(
    State(state): State<AppState>,
    Query(q): Query<DivergeQuery>,
) -> Result<Json<Value>, ApiError> {
    let rep = run_blocking(state.store.clone(), move |s| s.diverge(&q.pass, &q.fail)).await?;
    Ok(Json(serde_json::to_value(rep).map_err(RolloutError::Json)?))
}

#[derive(Debug, Deserialize)]
pub struct TopErrorsQuery {
    pub dataset: Option<String>,
    pub task_id: Option<String>,
    pub limit: Option<u32>,
}

pub async fn top_errors(
    State(state): State<AppState>,
    Query(q): Query<TopErrorsQuery>,
) -> Result<Json<Value>, ApiError> {
    let clusters = run_blocking(state.store.clone(), move |s| {
        s.top_errors(
            q.dataset.as_deref().filter(|v| !v.is_empty()),
            q.task_id.as_deref().filter(|v| !v.is_empty()),
            q.limit.unwrap_or(25),
        )
    })
    .await?;
    Ok(Json(json!({ "clusters": clusters, "count": clusters.len() })))
}

#[derive(Debug, Deserialize)]
pub struct RedactionsQuery {
    pub run_id: Option<String>,
    pub limit: Option<u32>,
}

pub async fn get_redactions(
    State(state): State<AppState>,
    Query(q): Query<RedactionsQuery>,
) -> Result<Json<Value>, ApiError> {
    let summary = run_blocking(state.store.clone(), move |s| {
        s.redaction_audit(
            q.run_id.as_deref().filter(|v| !v.is_empty()),
            q.limit.unwrap_or(100),
        )
    })
    .await?;
    Ok(Json(serde_json::to_value(summary).map_err(RolloutError::Json)?))
}

#[derive(Debug, Deserialize)]
pub struct ForkBody {
    pub at_step: u32,
    pub child_run_id: Option<String>,
}

pub async fn fork_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(body): Json<ForkBody>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let id_clone = id.clone();
    let res = run_blocking(state.store.clone(), move |s| {
        s.fork_run(&id_clone, body.at_step, body.child_run_id)
    })
    .await?;
    state.emit(
        "run_forked",
        &res.fork.child_run_id,
        format!("Forked {id} @ step {} -> {}", body.at_step, res.fork.child_run_id),
    );
    Ok((
        StatusCode::CREATED,
        Json(serde_json::to_value(res).map_err(RolloutError::Json)?),
    ))
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ExportRequestBody {
    #[serde(default = "default_export_format")]
    pub format: String,
    pub project: Option<String>,
    pub dataset: Option<String>,
    pub min_reward: Option<f64>,
    #[serde(default)]
    pub nonzero_variance_only: bool,
    #[serde(default)]
    pub require_token_ids: bool,
    #[serde(default = "default_margin")]
    pub min_margin: f64,
    pub limit: Option<u32>,
    #[serde(default)]
    pub preview: bool,
}

fn default_export_format() -> String {
    "grpo_jsonl".into()
}
fn default_margin() -> f64 {
    0.2
}

pub async fn export_data(
    State(state): State<AppState>,
    Json(body): Json<ExportRequestBody>,
) -> Result<Response, ApiError> {
    let fmt = body.format.to_ascii_lowercase();
    let opts = RlExportOptions {
        project: body.project.clone().filter(|s| !s.is_empty()),
        dataset: body.dataset.clone().filter(|s| !s.is_empty()),
        min_reward: body.min_reward,
        nonzero_variance_only: body.nonzero_variance_only,
        require_token_ids: body.require_token_ids,
        limit_runs: body.limit,
    };

    if body.preview {
        match fmt.as_str() {
            "dpo_jsonl" | "dpo" => {
                let ds = body.dataset.clone();
                let margin = body.min_margin;
                let lim = body.limit.unwrap_or(500);
                let pairs = run_blocking(state.store.clone(), move |s| {
                    s.mine_dpo_pairs(ds.as_deref().filter(|v| !v.is_empty()), margin, lim)
                })
                .await?;
                return Ok(Json(json!({
                    "format": "dpo_jsonl",
                    "pair_count": pairs.len(),
                    "sample": pairs.iter().take(5).collect::<Vec<_>>(),
                }))
                .into_response());
            }
            "grpo_jsonl" | "grpo" | "rlpack" => {
                let summary =
                    run_blocking(state.store.clone(), move |s| s.build_grpo_dataset(&opts)).await?;
                return Ok(Json(json!({
                    "format": fmt,
                    "total_candidate_runs": summary.total_candidate_runs,
                    "exported_records": summary.exported_records,
                    "kept_groups": summary.kept_groups,
                    "dropped_zero_variance_groups": summary.dropped_zero_variance_groups,
                    "exact_token_id_coverage": summary.exact_token_id_coverage,
                    "total_tokens_exported": summary.total_tokens_exported,
                    "sample": summary.records.iter().take(3).collect::<Vec<_>>(),
                }))
                .into_response());
            }
            "parquet_runs" | "parquet_steps" => {
                let is_steps = fmt == "parquet_steps";
                let filter = RunFilter {
                    project: body.project.clone().filter(|s| !s.is_empty()),
                    dataset: body.dataset.clone().filter(|s| !s.is_empty()),
                    min_reward: body.min_reward,
                    limit: body.limit,
                    ..Default::default()
                };
                let preview_val = run_blocking(state.store.clone(), move |s| {
                    let runs = s.list_runs(&filter)?;
                    let runs_count = runs.len();
                    let steps_count: u64 = runs.iter().map(|r| r.step_count as u64).sum();
                    let sample: Vec<Value> = if is_steps {
                        let mut out = Vec::new();
                        for r in runs.iter().take(3) {
                            if let Ok(detail) = s.get_run_detail(&r.run_id) {
                                for st in detail.steps.into_iter().take(3) {
                                    out.push(serde_json::to_value(st)?);
                                    if out.len() >= 5 {
                                        break;
                                    }
                                }
                            }
                            if out.len() >= 5 {
                                break;
                            }
                        }
                        out
                    } else {
                        runs.iter()
                            .take(5)
                            .map(serde_json::to_value)
                            .collect::<std::result::Result<Vec<_>, _>>()?
                    };
                    Ok(json!({
                        "format": if is_steps { "parquet_steps" } else { "parquet_runs" },
                        "runs_count": runs_count,
                        "steps_count": steps_count,
                        "sample": sample,
                    }))
                })
                .await?;
                return Ok(Json(preview_val).into_response());
            }
            other => {
                return Err(ApiError(RolloutError::InvalidInput(format!(
                    "unsupported export format '{other}' (expected grpo_jsonl, rlpack, dpo_jsonl, parquet_runs, parquet_steps)"
                ))));
            }
        }
    }

    match fmt.as_str() {
        "grpo_jsonl" | "grpo" => {
            let (_, jsonl) =
                run_blocking(state.store.clone(), move |s| s.export_grpo_jsonl(&opts)).await?;
            Ok((
                [
                    (header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8"),
                    (
                        header::CONTENT_DISPOSITION,
                        "attachment; filename=\"rolloutdb_grpo.jsonl\"",
                    ),
                ],
                jsonl,
            )
                .into_response())
        }
        "rlpack" => {
            let (_, bytes) =
                run_blocking(state.store.clone(), move |s| s.export_rlpack(&opts)).await?;
            Ok((
                [
                    (header::CONTENT_TYPE, "application/octet-stream"),
                    (
                        header::CONTENT_DISPOSITION,
                        "attachment; filename=\"rolloutdb_grpo.rlpack\"",
                    ),
                ],
                bytes,
            )
                .into_response())
        }
        "dpo_jsonl" | "dpo" => {
            let ds = body.dataset.clone();
            let margin = body.min_margin;
            let lim = body.limit.unwrap_or(500);
            let jsonl = run_blocking(state.store.clone(), move |s| {
                let pairs =
                    s.mine_dpo_pairs(ds.as_deref().filter(|v| !v.is_empty()), margin, lim)?;
                let mut out = String::new();
                for p in &pairs {
                    out.push_str(&serde_json::to_string(p)?);
                    out.push('\n');
                }
                Ok(out)
            })
            .await?;
            Ok((
                [
                    (header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8"),
                    (
                        header::CONTENT_DISPOSITION,
                        "attachment; filename=\"rolloutdb_dpo.jsonl\"",
                    ),
                ],
                jsonl,
            )
                .into_response())
        }
        "parquet_runs" | "parquet_steps" => {
            let filter = RunFilter {
                project: body.project.filter(|s| !s.is_empty()),
                dataset: body.dataset.filter(|s| !s.is_empty()),
                min_reward: body.min_reward,
                limit: body.limit,
                ..Default::default()
            };
            let want_steps = fmt == "parquet_steps";
            let bytes = run_blocking(state.store.clone(), move |s| {
                // RAII TempDir guarantees cleanup even if export_parquet fails
                let tmp = tempfile::tempdir()?;
                let runs_p = tmp.path().join("runs.parquet");
                let steps_p = tmp.path().join("steps.parquet");
                s.export_parquet(&filter, &runs_p, &steps_p)?;
                let target = if want_steps { &steps_p } else { &runs_p };
                let data = std::fs::read(target)?;
                Ok(data)
            })
            .await?;
            let disp = if want_steps {
                "attachment; filename=\"rolloutdb_steps.parquet\""
            } else {
                "attachment; filename=\"rolloutdb_runs.parquet\""
            };
            Ok((
                [
                    (header::CONTENT_TYPE, "application/vnd.apache.parquet"),
                    (header::CONTENT_DISPOSITION, disp),
                ],
                bytes,
            )
                .into_response())
        }
        other => Err(ApiError(RolloutError::InvalidInput(format!(
            "unsupported export format '{other}' (expected grpo_jsonl, rlpack, dpo_jsonl, parquet_runs, parquet_steps)"
        )))),
    }
}

pub async fn sse_stream(
    State(state): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.events_tx.subscribe();
    let stream = BroadcastStream::new(rx).map(|msg| match msg {
        Ok(ev) => {
            let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".into());
            Ok(Event::default().event(ev.kind).data(data))
        }
        Err(BroadcastStreamRecvError::Lagged(skipped)) => Ok(Event::default()
            .event("lagged")
            .data(json!({ "skipped": skipped }).to_string())),
    });
    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keep-alive"),
    )
}
