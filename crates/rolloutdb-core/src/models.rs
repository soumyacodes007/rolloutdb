use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum StepKind {
    Agent,
    Llm,
    Tool,
    Mcp,
    Retriever,
    Guardrail,
    Eval,
}

impl StepKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            StepKind::Agent => "AGENT",
            StepKind::Llm => "LLM",
            StepKind::Tool => "TOOL",
            StepKind::Mcp => "MCP",
            StepKind::Retriever => "RETRIEVER",
            StepKind::Guardrail => "GUARDRAIL",
            StepKind::Eval => "EVAL",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "AGENT" => StepKind::Agent,
            "LLM" | "CHAT" | "COMPLETION" => StepKind::Llm,
            "TOOL" | "FUNCTION" => StepKind::Tool,
            "MCP" => StepKind::Mcp,
            "RETRIEVER" | "SEARCH" => StepKind::Retriever,
            "GUARDRAIL" => StepKind::Guardrail,
            "EVAL" => StepKind::Eval,
            _ => StepKind::Tool,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum RunStatus {
    Ok,
    Error,
    Running,
    Unknown,
}

impl RunStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            RunStatus::Ok => "OK",
            RunStatus::Error => "ERROR",
            RunStatus::Running => "RUNNING",
            RunStatus::Unknown => "UNKNOWN",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "OK" | "SUCCEEDED" | "SUCCESS" | "PASS" | "PASSED" => RunStatus::Ok,
            "ERROR" | "FAILED" | "FAIL" => RunStatus::Error,
            "RUNNING" | "IN_PROGRESS" => RunStatus::Running,
            _ => RunStatus::Unknown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepInput {
    #[serde(default)]
    pub span_id: Option<String>,
    #[serde(default)]
    pub parent_span_id: Option<String>,
    pub step_index: u32,
    pub kind: StepKind,
    pub name: String,
    #[serde(default = "default_ok")]
    pub status: RunStatus,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub tool_name: Option<String>,
    /// Full prompt message array sent to the model on this turn (deduplicated via Merkle prefix DAG).
    #[serde(default)]
    pub input_messages: Vec<Message>,
    /// Tool schema definitions sent on this turn (content-addressed + hashed for cache-bust forensics).
    #[serde(default)]
    pub tools_schema: Option<Value>,
    #[serde(default)]
    pub input_text: Option<String>,
    #[serde(default)]
    pub output_text: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub error_message: Option<String>,
    #[serde(default)]
    pub input_tokens: u32,
    #[serde(default)]
    pub output_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
    #[serde(default)]
    pub cost_usd: f64,
    #[serde(default)]
    pub duration_ms: u64,
    #[serde(default)]
    pub started_at: Option<DateTime<Utc>>,
    /// Exact sampled token IDs for RL (0% retokenization drift).
    #[serde(default)]
    pub token_ids: Option<Vec<u32>>,
    /// Exact per-token logprobs aligned with `token_ids`.
    #[serde(default)]
    pub logprobs: Option<Vec<f32>>,
    /// Assistant-only training loss mask aligned with `token_ids`.
    #[serde(default)]
    pub loss_mask: Option<Vec<bool>>,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

fn default_ok() -> RunStatus {
    RunStatus::Ok
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestRunRequest {
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default = "default_project")]
    pub project: String,
    #[serde(default)]
    pub dataset: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub status: Option<RunStatus>,
    #[serde(default)]
    pub reward: Option<f64>,
    #[serde(default)]
    pub parent_run_id: Option<String>,
    #[serde(default)]
    pub fork_step: Option<u32>,
    #[serde(default)]
    pub tags: BTreeMap<String, String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    #[serde(default)]
    pub started_at: Option<DateTime<Utc>>,
    pub steps: Vec<StepInput>,
}

fn default_project() -> String {
    "default".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub run_id: String,
    pub project: String,
    pub dataset: Option<String>,
    pub task_id: Option<String>,
    pub name: String,
    pub model: Option<String>,
    pub status: RunStatus,
    pub reward: Option<f64>,
    pub parent_run_id: Option<String>,
    pub fork_step: Option<u32>,
    pub step_count: u32,
    pub error_count: u32,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_cost_usd: f64,
    pub total_duration_ms: u64,
    pub tags: BTreeMap<String, String>,
    pub metadata: BTreeMap<String, Value>,
    pub started_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepRecord {
    pub span_id: String,
    pub run_id: String,
    pub parent_span_id: Option<String>,
    pub step_index: u32,
    pub kind: StepKind,
    pub name: String,
    pub status: RunStatus,
    pub model: Option<String>,
    pub tool_name: Option<String>,
    pub prefix_hash: Option<String>,
    pub tools_schema_hash: Option<String>,
    pub tools_schema: Option<Value>,
    pub block_hashes: Vec<String>,
    pub prefix_chain: Vec<String>,
    pub input_messages: Vec<Message>,
    pub input_text: Option<String>,
    pub output_text: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub error_message: Option<String>,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub cached_tokens: u32,
    pub cost_usd: f64,
    pub duration_ms: u64,
    pub started_at: DateTime<Utc>,
    pub token_ids: Option<Vec<u32>>,
    pub logprobs: Option<Vec<f32>>,
    pub loss_mask: Option<Vec<bool>>,
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunDetail {
    pub run: RunSummary,
    pub steps: Vec<StepRecord>,
    pub evals: Vec<EvalRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRecord {
    pub eval_id: String,
    pub run_id: String,
    pub name: String,
    pub score: f64,
    pub passed: bool,
    pub reason: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForkRecord {
    pub fork_id: String,
    pub parent_run_id: String,
    pub child_run_id: String,
    pub fork_step: u32,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtsHit {
    pub span_id: String,
    pub run_id: String,
    pub name: String,
    pub tool_name: Option<String>,
    pub snippet: String,
    pub bm25_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RedactionEventRecord {
    pub event_id: String,
    pub run_id: String,
    pub span_id: Option<String>,
    pub rule_name: String,
    pub category: String,
    pub mode: String,
    pub match_count: u64,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RedactionAuditSummary {
    pub total_events: u64,
    pub total_matches: u64,
    pub affected_runs: u64,
    pub by_rule: BTreeMap<String, u64>,
    pub by_category: BTreeMap<String, u64>,
    pub recent_events: Vec<RedactionEventRecord>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunFilter {
    pub project: Option<String>,
    pub dataset: Option<String>,
    pub task_id: Option<String>,
    pub status: Option<RunStatus>,
    pub model: Option<String>,
    pub tool_name: Option<String>,
    pub min_reward: Option<f64>,
    pub max_reward: Option<f64>,
    pub search: Option<String>,
    pub limit: Option<u32>,
    pub offset: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageStats {
    pub total_runs: u64,
    pub total_steps: u64,
    pub total_evals: u64,
    pub unique_prefix_blocks: u64,
    pub total_block_references: u64,
    pub raw_message_bytes: u64,
    pub dedup_uncompressed_bytes: u64,
    pub compressed_block_bytes: u64,
    pub dedup_ratio: f64,
    pub total_compression_ratio: f64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_cost_usd: f64,
    pub pass_rate: f64,
    pub error_run_count: u64,
    pub p50_duration_ms: u64,
    pub p95_duration_ms: u64,
}
