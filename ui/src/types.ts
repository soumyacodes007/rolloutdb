export type StepKind =
  | 'AGENT'
  | 'LLM'
  | 'TOOL'
  | 'MCP'
  | 'RETRIEVER'
  | 'GUARDRAIL'
  | 'EVAL';

export type RunStatus = 'OK' | 'ERROR' | 'RUNNING' | 'UNKNOWN';

export interface ToolCall {
  id: string;
  name: string;
  arguments: unknown;
}

export interface Message {
  role: string;
  content: string;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
}

export interface RunSummary {
  run_id: string;
  project: string;
  dataset: string | null;
  task_id: string | null;
  name: string;
  model: string | null;
  status: RunStatus;
  reward: number | null;
  parent_run_id: string | null;
  fork_step: number | null;
  step_count: number;
  error_count: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_cached_tokens: number;
  total_cost_usd: number;
  total_duration_ms: number;
  tags: Record<string, string>;
  metadata: Record<string, unknown>;
  started_at: string;
  created_at: string;
}

export interface StepRecord {
  span_id: string;
  run_id: string;
  parent_span_id: string | null;
  step_index: number;
  kind: StepKind;
  name: string;
  status: RunStatus;
  model: string | null;
  tool_name: string | null;
  prefix_hash: string | null;
  tools_schema_hash: string | null;
  tools_schema: unknown | null;
  block_hashes: string[];
  prefix_chain: string[];
  input_messages: Message[];
  input_text: string | null;
  output_text: string | null;
  tool_calls: ToolCall[];
  error_message: string | null;
  input_tokens: number;
  output_tokens: number;
  cached_tokens: number;
  cost_usd: number;
  duration_ms: number;
  started_at: string;
  token_ids: number[] | null;
  logprobs: number[] | null;
  loss_mask: boolean[] | null;
  metadata: Record<string, unknown>;
}

export interface EvalRecord {
  eval_id: string;
  run_id: string;
  name: string;
  score: number;
  passed: boolean;
  reason: string | null;
  created_at: string;
}

export interface RunDetail {
  run: RunSummary;
  steps: StepRecord[];
  evals: EvalRecord[];
}

export interface StorageStats {
  total_runs: number;
  total_steps: number;
  total_evals: number;
  unique_prefix_blocks: number;
  total_block_references: number;
  raw_message_bytes: number;
  dedup_uncompressed_bytes: number;
  compressed_block_bytes: number;
  dedup_ratio: number;
  total_compression_ratio: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_cached_tokens: number;
  total_cost_usd: number;
  pass_rate: number;
  error_run_count: number;
  p50_duration_ms: number;
  p95_duration_ms: number;
}

export interface BustedRunSummary {
  run_id: string;
  run_name: string;
  model: string | null;
  bust_count: number;
  primary_cause: string;
  wasted_tokens: number;
  wasted_cost_usd: number;
}

export interface FleetCacheSummary {
  analyzed_runs: number;
  runs_with_busts: number;
  total_busts: number;
  total_wasted_tokens: number;
  total_wasted_cost_usd: number;
  overall_cache_hit_rate: number;
  busts_by_cause: Record<string, number>;
  top_busted_runs: BustedRunSummary[];
}

export interface StatsResponse {
  storage: StorageStats;
  cache: FleetCacheSummary;
}

export interface TurnCacheEvent {
  step_index: number;
  span_id: string;
  model: string | null;
  cause: string;
  busted: boolean;
  divergence_message_index: number | null;
  prev_message_count: number;
  cur_message_count: number;
  shared_prefix_messages: number;
  input_tokens: number;
  cached_tokens: number;
  wasted_tokens: number;
  wasted_cost_usd: number;
  explanation: string;
}

export interface CacheAnalysisReport {
  run_id: string;
  total_llm_turns: number;
  clean_hits: number;
  bust_count: number;
  total_input_tokens: number;
  total_cached_tokens: number;
  cache_hit_rate: number;
  total_wasted_tokens: number;
  total_wasted_cost_usd: number;
  first_bust_step: number | null;
  primary_cause: string | null;
  turns: TurnCacheEvent[];
}

export interface SeqMatchResult {
  run_id: string;
  run_name: string;
  project: string;
  model: string | null;
  status: RunStatus;
  reward: number | null;
  step_count: number;
  matched_step_indices: number[];
  matched_summary: string;
}

export interface HybridSearchHit {
  span_id: string;
  run_id: string;
  run_name: string;
  step_index: number;
  kind: string;
  name: string;
  tool_name: string | null;
  status: string;
  snippet: string;
  bm25_rank: number | null;
  vector_rank: number | null;
  vector_score: number;
  rrf_score: number;
  matched_by: 'hybrid' | 'vector' | 'bm25' | 'none' | string;
}

export type DiffOp = 'EQUAL' | 'MODIFIED' | 'INSERT' | 'DELETE';

export interface DiffStepSide {
  step_index: number;
  span_id: string;
  kind: StepKind;
  name: string;
  tool_name: string | null;
  status: RunStatus;
  input_preview: string | null;
  output_preview: string;
  error_message: string | null;
  tool_calls: ToolCall[];
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  duration_ms: number;
}

export interface DiffRow {
  op: DiffOp;
  left: DiffStepSide | null;
  right: DiffStepSide | null;
  detail: string;
}

export interface TrajectoryDiff {
  run_a: RunSummary;
  run_b: RunSummary;
  first_divergence_row: number | null;
  equal_steps: number;
  modified_steps: number;
  inserted_steps: number;
  deleted_steps: number;
  token_delta: number;
  cost_delta_usd: number;
  duration_delta_ms: number;
  rows: DiffRow[];
}

export interface ErrorCluster {
  tool_name: string;
  error_signature: string;
  occurrence_count: number;
  failing_run_count: number;
  passing_run_count: number;
  failing_run_rate: number;
  sample_run_ids: string[];
}

export interface RedactionEventRecord {
  event_id: string;
  run_id: string;
  span_id: string | null;
  rule_name: string;
  category: string;
  mode: string;
  match_count: number;
  created_at: string;
}

export interface RedactionAuditSummary {
  total_events: number;
  total_matches: number;
  affected_runs: number;
  by_rule: Record<string, number>;
  by_category: Record<string, number>;
  recent_events: RedactionEventRecord[];
}

export type ExportFormat =
  | 'grpo_jsonl'
  | 'rlpack'
  | 'dpo_jsonl'
  | 'parquet_runs'
  | 'parquet_steps';

export interface ExportRequestParams {
  format: ExportFormat;
  project?: string;
  dataset?: string;
  min_reward?: number;
  nonzero_variance_only?: boolean;
  require_token_ids?: boolean;
  min_margin?: number;
  limit?: number;
  preview?: boolean;
}

export interface ExportPreviewResponse {
  format: string;
  // GRPO / RLPack / Parquet preview fields
  total_candidate_runs?: number;
  exported_records?: number;
  kept_groups?: number;
  dropped_zero_variance_groups?: number;
  exact_token_id_coverage?: number;
  total_tokens_exported?: number;
  // DPO preview field
  pair_count?: number;
  // Parquet preview fields
  runs_count?: number;
  steps_count?: number;
  sample?: unknown[];
}

export interface QueryResult {
  kind: string;
  columns: string[];
  rows: unknown[][];
  row_count: number;
  truncated: boolean;
  elapsed_ms: number;
  summary: string;
  payload?: unknown;
}

export interface ForkResult {
  fork: {
    fork_id: string;
    parent_run_id: string;
    child_run_id: string;
    fork_step: number;
    created_at: string;
  };
  child_run: RunSummary;
  reconstructed_messages: Message[];
  tools_schema: unknown | null;
  tool_cassettes: Array<{
    step_index: number;
    tool_name: string;
    input_text: string | null;
    output_text: string | null;
    status: RunStatus;
    error_message: string | null;
  }>;
}
