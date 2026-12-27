pub mod api;
pub mod mcp;
pub mod proxy;
pub mod seed;
pub mod ui;

use axum::extract::DefaultBodyLimit;
use axum::http::{header, HeaderName, Method};
use axum::routing::{delete, get, patch, post};
use axum::Router;
use chrono::{DateTime, Utc};
use rolloutdb_core::RolloutStore;
use rolloutdb_redact::RedactMode;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::broadcast;
use tower_http::cors::{Any, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::trace::TraceLayer;

pub const MAX_BODY_BYTES: usize = 32 * 1024 * 1024; // 32 MiB

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamEvent {
    pub kind: String,
    pub run_id: String,
    pub summary: String,
    pub timestamp: DateTime<Utc>,
}

#[derive(Clone)]
pub struct AppState {
    pub store: Arc<RolloutStore>,
    pub events_tx: broadcast::Sender<StreamEvent>,
    pub http_client: reqwest::Client,
    pub openai_upstream: String,
    pub anthropic_upstream: String,
    pub default_redact_mode: RedactMode,
}

fn normalize_upstream(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .trim_end_matches('/')
        .to_string()
}

impl AppState {
    pub fn new(
        store: Arc<RolloutStore>,
        openai_upstream: String,
        anthropic_upstream: String,
    ) -> Self {
        let (events_tx, _) = broadcast::channel(512);
        let http_client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(30))
            .read_timeout(std::time::Duration::from_secs(300))
            .build()
            .expect("reqwest client");
        Self {
            store,
            events_tx,
            http_client,
            openai_upstream: normalize_upstream(&openai_upstream),
            anthropic_upstream: normalize_upstream(&anthropic_upstream),
            default_redact_mode: RedactMode::Audit,
        }
    }

    pub fn with_redact_mode(mut self, mode: RedactMode) -> Self {
        self.default_redact_mode = mode;
        self
    }

    pub fn emit(&self, kind: &str, run_id: &str, summary: impl Into<String>) {
        let _ = self.events_tx.send(StreamEvent {
            kind: kind.to_string(),
            run_id: run_id.to_string(),
            summary: summary.into(),
            timestamp: Utc::now(),
        });
    }
}

pub fn build_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers(Any)
        .expose_headers([
            HeaderName::from_static("x-rolloutdb-run-id"),
            header::CONTENT_DISPOSITION,
        ]);

    Router::new()
        .route("/health", get(api::health))
        // Core REST API
        .route("/api/v1/stats", get(api::get_stats))
        .route("/api/v1/runs", get(api::list_runs))
        .route("/api/v1/ingest", post(api::ingest_runs))
        .route("/api/v1/runs/:id", get(api::get_run))
        .route("/api/v1/runs/:id", delete(api::delete_run))
        .route("/api/v1/runs/:id", patch(api::patch_run))
        .route("/api/v1/runs/:id/steps", post(api::append_step))
        .route("/api/v1/runs/:id/evals", post(api::add_eval))
        .route("/api/v1/runs/:id/cache", get(api::analyze_cache))
        .route("/api/v1/runs/:id/fork", post(api::fork_run))
        .route("/api/v1/cache/summary", get(api::cache_summary))
        .route("/api/v1/query", post(api::run_query))
        .route("/api/v1/search/fts", get(api::search_fts))
        .route("/api/v1/search/hybrid", get(api::search_hybrid_get).post(api::search_hybrid_post))
        .route("/api/v1/steps/:span_id/embedding", post(api::upsert_embedding))
        .route("/api/v1/seq-match", get(api::seq_match))
        .route("/api/v1/diff", get(api::diff_runs))
        .route("/api/v1/diverge", get(api::diverge_runs))
        .route("/api/v1/top-errors", get(api::top_errors))
        .route("/api/v1/redactions", get(api::get_redactions))
        .route("/api/v1/export", post(api::export_data))
        .route("/api/v1/stream", get(api::sse_stream))
        // Drop-In Transparent LLM Proxy & OpenTelemetry OTLP Ingestion
        .route("/v1/chat/completions", post(proxy::openai_chat_completions))
        .route("/v1/messages", post(proxy::anthropic_messages))
        .route("/v1/traces", post(api::otlp_ingest_traces))
        // Built-In Streamable HTTP MCP Server
        .route("/mcp", post(mcp::mcp_http_handler))
        // Embedded LangSmith-Style Studio UI (single binary, zero external server)
        .fallback(ui::static_handler)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(RequestBodyLimitLayer::new(MAX_BODY_BYTES))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
