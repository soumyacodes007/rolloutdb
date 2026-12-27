//! Agent Trajectory Forensics:
//! - `analyze_cache`: Merkle prefix chain cache-bust detector & root-cause classifier
//! - `fleet_cache_summary`: Fleet-wide cache waste breakdown by root cause
//! - `diff_trajectories`: Bounded flat-1D LCS step alignment & argument/token/latency deltas
//! - `diverge`: Exact first-divergence pinpointer between a passing & failing run
//! - `top_errors`: Normalized failure clustering with true cohort pass-vs-fail rates
//! - `fork_run`: Zero-copy Copy-on-Write (CoW) trajectory branch + tool replay cassettes

use crate::error::{Result, RolloutError};
use crate::merkle::hash_value_canonical;
use crate::models::{
    ForkRecord, Message, RunFilter, RunStatus, RunSummary, StepKind, StepRecord, ToolCall,
};
use crate::store::{load_steps_for_run, RolloutStore};
use chrono::Utc;
use regex::Regex;
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;
use uuid::Uuid;

pub const MAX_LCS_CELLS: usize = 4_000_000; // ~16 MiB cap for flat u32 DP matrix

// =========================
// 1. Prompt Cache Analysis
// =========================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheBustCause {
    CleanPrefixHit,
    InitialTurn,
    ToolSchemaReordered,
    ToolSchemaChanged,
    TimestampInjected,
    SystemPromptChanged,
    HistoryMutated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnCacheEvent {
    pub step_index: u32,
    pub span_id: String,
    pub model: Option<String>,
    pub cause: CacheBustCause,
    pub busted: bool,
    pub divergence_message_index: Option<usize>,
    pub prev_message_count: usize,
    pub cur_message_count: usize,
    pub shared_prefix_messages: usize,
    pub input_tokens: u32,
    pub cached_tokens: u32,
    pub wasted_tokens: u32,
    pub wasted_cost_usd: f64,
    pub explanation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheAnalysisReport {
    pub run_id: String,
    pub total_llm_turns: usize,
    pub clean_hits: usize,
    pub bust_count: usize,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub cache_hit_rate: f64,
    pub total_wasted_tokens: u64,
    pub total_wasted_cost_usd: f64,
    pub first_bust_step: Option<u32>,
    pub primary_cause: Option<CacheBustCause>,
    pub turns: Vec<TurnCacheEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FleetCacheSummary {
    pub analyzed_runs: usize,
    pub runs_with_busts: usize,
    pub total_busts: usize,
    pub total_wasted_tokens: u64,
    pub total_wasted_cost_usd: f64,
    pub overall_cache_hit_rate: f64,
    pub busts_by_cause: BTreeMap<String, usize>,
    pub top_busted_runs: Vec<BustedRunSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BustedRunSummary {
    pub run_id: String,
    pub run_name: String,
    pub model: Option<String>,
    pub bust_count: usize,
    pub primary_cause: CacheBustCause,
    pub wasted_tokens: u64,
    pub wasted_cost_usd: f64,
}

fn dynamic_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?|\b1[6789]\d{8}(\d{3})?\b|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|timestamp\s*[:=]\s*\S+|request_id\s*[:=]\s*\S+|current_time\s*[:=]\s*\S+)",
        )
        .unwrap()
    })
}

fn looks_like_timestamp_or_nonce_injection(prev_text: &str, cur_text: &str) -> bool {
    let re = dynamic_token_regex();
    let p_norm = re.replace_all(prev_text, "<DYN>");
    let c_norm = re.replace_all(cur_text, "<DYN>");
    prev_text != cur_text && p_norm == c_norm
}

fn is_system_or_developer_role(role: &str) -> bool {
    role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer")
}

fn tools_schema_is_reordered_only(prev: Option<&Value>, cur: Option<&Value>) -> bool {
    let (Some(Value::Array(a)), Some(Value::Array(b))) = (prev, cur) else {
        return false;
    };
    if a.len() != b.len() {
        return false;
    }
    let mut ha: Vec<String> = a
        .iter()
        .filter_map(|v| hash_value_canonical(v).ok())
        .collect();
    let mut hb: Vec<String> = b
        .iter()
        .filter_map(|v| hash_value_canonical(v).ok())
        .collect();
    if ha.len() != a.len() || hb.len() != b.len() {
        return false;
    }
    if ha == hb {
        return false;
    }
    ha.sort();
    hb.sort();
    ha == hb
}

fn estimate_wasted_cost(turn: &StepRecord, wasted_tokens: u32) -> f64 {
    if wasted_tokens == 0 {
        return 0.0;
    }
    if turn.input_tokens > 0 && turn.cost_usd > 0.0 {
        // Account for ~90% cache-read discount already reflected in `turn.cost_usd`.
        let uncached_in = turn.input_tokens.saturating_sub(turn.cached_tokens) as f64;
        let eff_units =
            (uncached_in + turn.cached_tokens as f64 * 0.10 + turn.output_tokens as f64 * 3.0)
                .max(1.0);
        let uncached_in_unit_price = turn.cost_usd / eff_units;
        wasted_tokens as f64 * uncached_in_unit_price * 0.90
    } else {
        // Fallback ~$3.00 per 1M uncached input tokens * 0.90 savings lost
        (wasted_tokens as f64 / 1_000_000.0) * 2.70
    }
}

fn msg_weight(m: &Message) -> usize {
    m.content.len().max(1)
        + m.tool_calls
            .iter()
            .map(|tc| tc.name.len() + tc.arguments.to_string().len())
            .sum::<usize>()
}

pub fn analyze_cache_steps(run_id: &str, steps: &[StepRecord]) -> CacheAnalysisReport {
    let llm_turns: Vec<&StepRecord> = steps
        .iter()
        .filter(|s| s.kind == StepKind::Llm && !s.input_messages.is_empty())
        .collect();

    let mut turns = Vec::with_capacity(llm_turns.len());
    let mut clean_hits = 0usize;
    let mut bust_count = 0usize;
    let mut total_input_tokens = 0u64;
    let mut total_cached_tokens = 0u64;
    let mut total_wasted_tokens = 0u64;
    let mut total_wasted_cost = 0.0f64;
    let mut first_bust_step: Option<u32> = None;
    let mut cause_stats: HashMap<CacheBustCause, (u64, usize, u32)> = HashMap::new();

    for (i, cur) in llm_turns.iter().enumerate() {
        total_input_tokens += cur.input_tokens as u64;
        total_cached_tokens += cur.cached_tokens as u64;

        if i == 0 {
            turns.push(TurnCacheEvent {
                step_index: cur.step_index,
                span_id: cur.span_id.clone(),
                model: cur.model.clone(),
                cause: CacheBustCause::InitialTurn,
                busted: false,
                divergence_message_index: None,
                prev_message_count: 0,
                cur_message_count: cur.input_messages.len(),
                shared_prefix_messages: 0,
                input_tokens: cur.input_tokens,
                cached_tokens: cur.cached_tokens,
                wasted_tokens: 0,
                wasted_cost_usd: 0.0,
                explanation: "Initial LLM turn — populates KV prompt cache.".into(),
            });
            continue;
        }

        let prev = llm_turns[i - 1];
        let cacheable_cap = prev.input_tokens.min(cur.input_tokens);

        // 1. Check tool schema hash first (tools sit at position 0 of the KV cache).
        if prev.tools_schema_hash != cur.tools_schema_hash {
            let reordered = tools_schema_is_reordered_only(
                prev.tools_schema.as_ref(),
                cur.tools_schema.as_ref(),
            );
            let cause = if reordered {
                CacheBustCause::ToolSchemaReordered
            } else {
                CacheBustCause::ToolSchemaChanged
            };
            let wasted = cacheable_cap.saturating_sub(cur.cached_tokens);
            let wasted_cost = estimate_wasted_cost(cur, wasted);
            bust_count += 1;
            total_wasted_tokens += wasted as u64;
            total_wasted_cost += wasted_cost;
            if first_bust_step.is_none() {
                first_bust_step = Some(cur.step_index);
            }
            let entry = cause_stats.entry(cause).or_insert((0, 0, cur.step_index));
            entry.0 += wasted as u64;
            entry.1 += 1;

            let explanation = if reordered {
                "Tool definitions array was reordered between turns — identical tools, but array order broke KV prefix hash at offset 0.".into()
            } else {
                "Tool schema definitions changed between turns — invalidated entire prompt prefix from offset 0.".into()
            };
            turns.push(TurnCacheEvent {
                step_index: cur.step_index,
                span_id: cur.span_id.clone(),
                model: cur.model.clone(),
                cause,
                busted: true,
                divergence_message_index: Some(0),
                prev_message_count: prev.input_messages.len(),
                cur_message_count: cur.input_messages.len(),
                shared_prefix_messages: 0,
                input_tokens: cur.input_tokens,
                cached_tokens: cur.cached_tokens,
                wasted_tokens: wasted,
                wasted_cost_usd: wasted_cost,
                explanation,
            });
            continue;
        }

        // 2. Walk cumulative Merkle prefix hashes (fallback to message equality if prefix_chain absent).
        let use_chain = !prev.prefix_chain.is_empty() && !cur.prefix_chain.is_empty();
        let min_len = if use_chain {
            prev.prefix_chain.len().min(cur.prefix_chain.len())
        } else {
            prev.input_messages.len().min(cur.input_messages.len())
        };
        let mut shared = 0usize;
        while shared < min_len {
            let eq = if use_chain {
                prev.prefix_chain[shared] == cur.prefix_chain[shared]
            } else {
                prev.input_messages[shared] == cur.input_messages[shared]
            };
            if !eq {
                break;
            }
            shared += 1;
        }

        let prev_len = prev.input_messages.len();
        let cur_len = cur.input_messages.len();
        if shared == prev_len && cur_len >= prev_len {
            clean_hits += 1;
            turns.push(TurnCacheEvent {
                step_index: cur.step_index,
                span_id: cur.span_id.clone(),
                model: cur.model.clone(),
                cause: CacheBustCause::CleanPrefixHit,
                busted: false,
                divergence_message_index: None,
                prev_message_count: prev_len,
                cur_message_count: cur_len,
                shared_prefix_messages: shared,
                input_tokens: cur.input_tokens,
                cached_tokens: cur.cached_tokens,
                wasted_tokens: 0,
                wasted_cost_usd: 0.0,
                explanation: format!("Clean KV prefix hit across all {shared} prior messages."),
            });
        } else {
            let (cause, explanation) = if shared < prev_len && shared < cur_len {
                let pm = &prev.input_messages[shared];
                let cm = &cur.input_messages[shared];
                if looks_like_timestamp_or_nonce_injection(&pm.content, &cm.content) {
                    (
                        CacheBustCause::TimestampInjected,
                        format!(
                            "Dynamic timestamp/UUID injected in message[{shared}] (role='{}'), busting prefix cache for {} subsequent messages.",
                            cm.role,
                            prev_len.saturating_sub(shared)
                        ),
                    )
                } else if shared == 0
                    && (is_system_or_developer_role(&pm.role) || is_system_or_developer_role(&cm.role))
                {
                    (
                        CacheBustCause::SystemPromptChanged,
                        format!(
                            "System/developer prompt at message[0] changed or was removed between step {} and step {}, invalidating 100% of KV prefix.",
                            prev.step_index, cur.step_index
                        ),
                    )
                } else {
                    (
                        CacheBustCause::HistoryMutated,
                        format!(
                            "Historical message[{shared}] (role='{}') was rewritten or compressed mid-trajectory, invalidating tail prefix.",
                            cm.role
                        ),
                    )
                }
            } else {
                (
                    CacheBustCause::HistoryMutated,
                    format!(
                        "Message history was truncated from {prev_len} to {cur_len} messages between turns."
                    ),
                )
            };

            // Weight invalidated fraction by actual message byte lengths rather than unweighted count.
            let total_prev_weight: usize = prev.input_messages.iter().map(msg_weight).sum();
            let invalidated_weight: usize = prev.input_messages[shared..].iter().map(msg_weight).sum();
            let invalidated_frac = if total_prev_weight == 0 {
                1.0
            } else {
                invalidated_weight as f64 / total_prev_weight as f64
            };
            let est_invalidated = ((cacheable_cap as f64) * invalidated_frac).round() as u32;
            let uncached_cacheable = cacheable_cap.saturating_sub(cur.cached_tokens);
            let wasted = est_invalidated.min(uncached_cacheable);
            let wasted_cost = estimate_wasted_cost(cur, wasted);

            bust_count += 1;
            total_wasted_tokens += wasted as u64;
            total_wasted_cost += wasted_cost;
            if first_bust_step.is_none() {
                first_bust_step = Some(cur.step_index);
            }
            let entry = cause_stats.entry(cause).or_insert((0, 0, cur.step_index));
            entry.0 += wasted as u64;
            entry.1 += 1;

            turns.push(TurnCacheEvent {
                step_index: cur.step_index,
                span_id: cur.span_id.clone(),
                model: cur.model.clone(),
                cause,
                busted: true,
                divergence_message_index: Some(shared),
                prev_message_count: prev_len,
                cur_message_count: cur_len,
                shared_prefix_messages: shared,
                input_tokens: cur.input_tokens,
                cached_tokens: cur.cached_tokens,
                wasted_tokens: wasted,
                wasted_cost_usd: wasted_cost,
                explanation,
            });
        }
    }

    // Dominant primary cause: highest total wasted_tokens, tie-breaking by bust count then earliest step.
    let primary_cause = cause_stats
        .into_iter()
        .max_by(|a, b| {
            a.1 .0
                .cmp(&b.1 .0)
                .then_with(|| a.1 .1.cmp(&b.1 .1))
                .then_with(|| b.1 .2.cmp(&a.1 .2))
        })
        .map(|(cause, _)| cause);

    let cache_hit_rate = if total_input_tokens > 0 {
        (total_cached_tokens as f64 / total_input_tokens as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    CacheAnalysisReport {
        run_id: run_id.to_string(),
        total_llm_turns: llm_turns.len(),
        clean_hits,
        bust_count,
        total_input_tokens,
        total_cached_tokens,
        cache_hit_rate,
        total_wasted_tokens,
        total_wasted_cost_usd: total_wasted_cost,
        first_bust_step,
        primary_cause,
        turns,
    }
}

// =========================
// 2. Trajectory LCS Diff & Divergence
// =========================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum DiffOp {
    Equal,
    Modified,
    Insert,
    Delete,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffStepSide {
    pub step_index: u32,
    pub span_id: String,
    pub kind: StepKind,
    pub name: String,
    pub tool_name: Option<String>,
    pub status: RunStatus,
    pub input_preview: Option<String>,
    pub output_preview: String,
    pub error_message: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub cost_usd: f64,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffRow {
    pub op: DiffOp,
    pub left: Option<DiffStepSide>,
    pub right: Option<DiffStepSide>,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryDiff {
    pub run_a: RunSummary,
    pub run_b: RunSummary,
    pub first_divergence_row: Option<usize>,
    pub equal_steps: usize,
    pub modified_steps: usize,
    pub inserted_steps: usize,
    pub deleted_steps: usize,
    pub token_delta: i64,
    pub cost_delta_usd: f64,
    pub duration_delta_ms: i64,
    pub rows: Vec<DiffRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivergenceReport {
    pub pass_run_id: String,
    pub fail_run_id: String,
    pub diverged_at_row: Option<usize>,
    pub pass_step: Option<DiffStepSide>,
    pub fail_step: Option<DiffStepSide>,
    pub summary: String,
    pub diff: TrajectoryDiff,
}

fn step_signature(s: &StepRecord) -> (StepKind, String) {
    let label = s
        .tool_name
        .as_deref()
        .unwrap_or(&s.name)
        .to_ascii_lowercase();
    (s.kind, label)
}

fn to_side(s: &StepRecord) -> DiffStepSide {
    let preview = s
        .output_text
        .as_deref()
        .or(s.error_message.as_deref())
        .unwrap_or("")
        .chars()
        .take(240)
        .collect();
    DiffStepSide {
        step_index: s.step_index,
        span_id: s.span_id.clone(),
        kind: s.kind,
        name: s.name.clone(),
        tool_name: s.tool_name.clone(),
        status: s.status,
        input_preview: s.input_text.as_deref().map(|t| t.chars().take(240).collect()),
        output_preview: preview,
        error_message: s.error_message.clone(),
        tool_calls: s.tool_calls.clone(),
        input_tokens: s.input_tokens,
        output_tokens: s.output_tokens,
        cost_usd: s.cost_usd,
        duration_ms: s.duration_ms,
    }
}

fn compare_aligned_pair(
    a: &StepRecord,
    b: &StepRecord,
    equal_steps: &mut usize,
    modified_steps: &mut usize,
) -> DiffRow {
    let same_status = a.status == b.status;
    let same_input = a.input_text == b.input_text;
    let same_tools = a.tool_calls == b.tool_calls;
    let same_out = a.output_text == b.output_text && a.error_message == b.error_message;
    let (op, detail) = if same_status && same_input && same_tools && same_out {
        *equal_steps += 1;
        (DiffOp::Equal, "Identical step".into())
    } else {
        *modified_steps += 1;
        let mut diffs = Vec::new();
        if !same_status {
            diffs.push(format!("status {} -> {}", a.status.as_str(), b.status.as_str()));
        }
        if !same_input {
            diffs.push("input/args changed".into());
        }
        if !same_tools {
            diffs.push("tool_calls changed".into());
        }
        if !same_out {
            diffs.push("output/error changed".into());
        }
        (DiffOp::Modified, diffs.join(", "))
    };
    DiffRow {
        op,
        left: Some(to_side(a)),
        right: Some(to_side(b)),
        detail,
    }
}

pub fn compute_trajectory_diff(
    run_a: RunSummary,
    steps_a: &[StepRecord],
    run_b: RunSummary,
    steps_b: &[StepRecord],
) -> Result<TrajectoryDiff> {
    let sig_a: Vec<(StepKind, String)> = steps_a.iter().map(step_signature).collect();
    let sig_b: Vec<(StepKind, String)> = steps_b.iter().map(step_signature).collect();

    // Strip common prefix and suffix in O(min(n, m)) before running DP LCS.
    let mut prefix = 0usize;
    while prefix < sig_a.len() && prefix < sig_b.len() && sig_a[prefix] == sig_b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (sig_a.len() - prefix)
        && suffix < (sig_b.len() - prefix)
        && sig_a[sig_a.len() - 1 - suffix] == sig_b[sig_b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mid_a = &steps_a[prefix..steps_a.len() - suffix];
    let mid_b = &steps_b[prefix..steps_b.len() - suffix];
    let mid_sig_a = &sig_a[prefix..sig_a.len() - suffix];
    let mid_sig_b = &sig_b[prefix..sig_b.len() - suffix];

    let n = mid_a.len();
    let m = mid_b.len();
    let cells = (n + 1)
        .checked_mul(m + 1)
        .ok_or_else(|| RolloutError::QueryRejected("trajectory diff matrix overflow".into()))?;
    if cells > MAX_LCS_CELLS {
        return Err(RolloutError::QueryRejected(format!(
            "trajectory diff middle region ({n} x {m} = {cells} cells) exceeds cap {MAX_LCS_CELLS}"
        )));
    }

    let mut rows = Vec::with_capacity(steps_a.len().max(steps_b.len()));
    let mut equal_steps = 0usize;
    let mut modified_steps = 0usize;
    let mut inserted_steps = 0usize;
    let mut deleted_steps = 0usize;

    // 1. Common prefix rows
    for k in 0..prefix {
        rows.push(compare_aligned_pair(
            &steps_a[k],
            &steps_b[k],
            &mut equal_steps,
            &mut modified_steps,
        ));
    }

    // 2. Flat 1D u32 DP LCS over the trimmed middle slice
    let stride = m + 1;
    let mut dp = vec![0u32; cells];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i * stride + j] = if mid_sig_a[i] == mid_sig_b[j] {
                dp[(i + 1) * stride + (j + 1)] + 1
            } else {
                dp[(i + 1) * stride + j].max(dp[i * stride + (j + 1)])
            };
        }
    }

    let mut i = 0;
    let mut j = 0;
    while i < n && j < m {
        if mid_sig_a[i] == mid_sig_b[j] {
            rows.push(compare_aligned_pair(
                &mid_a[i],
                &mid_b[j],
                &mut equal_steps,
                &mut modified_steps,
            ));
            i += 1;
            j += 1;
        } else if dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)] {
            deleted_steps += 1;
            rows.push(DiffRow {
                op: DiffOp::Delete,
                left: Some(to_side(&mid_a[i])),
                right: None,
                detail: format!("Only in {} ({})", run_a.run_id, mid_a[i].name),
            });
            i += 1;
        } else {
            inserted_steps += 1;
            rows.push(DiffRow {
                op: DiffOp::Insert,
                left: None,
                right: Some(to_side(&mid_b[j])),
                detail: format!("Only in {} ({})", run_b.run_id, mid_b[j].name),
            });
            j += 1;
        }
    }
    while i < n {
        deleted_steps += 1;
        rows.push(DiffRow {
            op: DiffOp::Delete,
            left: Some(to_side(&mid_a[i])),
            right: None,
            detail: format!("Only in {} ({})", run_a.run_id, mid_a[i].name),
        });
        i += 1;
    }
    while j < m {
        inserted_steps += 1;
        rows.push(DiffRow {
            op: DiffOp::Insert,
            left: None,
            right: Some(to_side(&mid_b[j])),
            detail: format!("Only in {} ({})", run_b.run_id, mid_b[j].name),
        });
        j += 1;
    }

    // 3. Common suffix rows
    for k in 0..suffix {
        let idx_a = steps_a.len() - suffix + k;
        let idx_b = steps_b.len() - suffix + k;
        rows.push(compare_aligned_pair(
            &steps_a[idx_a],
            &steps_b[idx_b],
            &mut equal_steps,
            &mut modified_steps,
        ));
    }

    let first_divergence_row = rows.iter().position(|r| r.op != DiffOp::Equal);
    let tokens_a = (run_a.total_input_tokens as i128) + (run_a.total_output_tokens as i128);
    let tokens_b = (run_b.total_input_tokens as i128) + (run_b.total_output_tokens as i128);
    let token_delta = (tokens_b - tokens_a).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let cost_delta_usd = run_b.total_cost_usd - run_a.total_cost_usd;
    let duration_delta_ms = ((run_b.total_duration_ms as i128) - (run_a.total_duration_ms as i128))
        .clamp(i64::MIN as i128, i64::MAX as i128) as i64;

    Ok(TrajectoryDiff {
        run_a,
        run_b,
        first_divergence_row,
        equal_steps,
        modified_steps,
        inserted_steps,
        deleted_steps,
        token_delta,
        cost_delta_usd,
        duration_delta_ms,
        rows,
    })
}

// =========================
// 3. Cohort Top-Errors Clustering
// =========================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorCluster {
    pub tool_name: String,
    pub error_signature: String,
    pub occurrence_count: usize,
    pub failing_run_count: usize,
    pub passing_run_count: usize,
    pub failing_run_rate: f64,
    pub sample_run_ids: Vec<String>,
}

fn error_norm_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(\b[0-9a-fA-F]{8,}\b|line \d+|:\d+:\d+|\b\d{3,}\b)").unwrap()
    })
}

fn normalize_error_signature(err: &str) -> String {
    let first_line = err.lines().next().unwrap_or(err).trim();
    let normalized = error_norm_regex().replace_all(first_line, "<N>");
    normalized.chars().take(120).collect()
}

// =========================
// 4. Zero-Copy CoW Fork
// =========================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCassette {
    pub step_index: u32,
    pub tool_name: String,
    pub input_text: Option<String>,
    pub output_text: Option<String>,
    pub status: RunStatus,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForkResult {
    pub fork: ForkRecord,
    pub child_run: RunSummary,
    pub reconstructed_messages: Vec<Message>,
    pub tools_schema: Option<Value>,
    pub tool_cassettes: Vec<ToolCassette>,
}

impl RolloutStore {
    pub fn analyze_cache(&self, run_id: &str) -> Result<CacheAnalysisReport> {
        let detail = self.get_run_detail(run_id)?;
        Ok(analyze_cache_steps(run_id, &detail.steps))
    }

    pub fn fleet_cache_summary(&self, limit_runs: u32) -> Result<FleetCacheSummary> {
        let (runs, _) = self.list_runs_internal(
            &RunFilter {
                limit: Some(limit_runs.clamp(1, 500)),
                ..Default::default()
            },
            Some(500),
        )?;

        let mut runs_with_busts = 0usize;
        let mut total_busts = 0usize;
        let mut total_wasted_tokens = 0u64;
        let mut total_wasted_cost = 0.0f64;
        let mut total_in = 0u64;
        let mut total_cached = 0u64;
        let mut busts_by_cause: BTreeMap<String, usize> = BTreeMap::new();
        let mut top_busted: Vec<BustedRunSummary> = Vec::new();

        for run in &runs {
            let steps = {
                let conn = self.conn.lock();
                load_steps_for_run(&conn, &run.run_id)?
            };
            let report = analyze_cache_steps(&run.run_id, &steps);
            total_in += report.total_input_tokens;
            total_cached += report.total_cached_tokens;
            if report.bust_count > 0 {
                runs_with_busts += 1;
                total_busts += report.bust_count;
                total_wasted_tokens += report.total_wasted_tokens;
                total_wasted_cost += report.total_wasted_cost_usd;
                for t in &report.turns {
                    if t.busted {
                        let key = serde_json::to_value(t.cause)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_string))
                            .unwrap_or_else(|| "unknown".into());
                        *busts_by_cause.entry(key).or_insert(0) += 1;
                    }
                }
                if let Some(cause) = report.primary_cause {
                    top_busted.push(BustedRunSummary {
                        run_id: run.run_id.clone(),
                        run_name: run.name.clone(),
                        model: run.model.clone(),
                        bust_count: report.bust_count,
                        primary_cause: cause,
                        wasted_tokens: report.total_wasted_tokens,
                        wasted_cost_usd: report.total_wasted_cost_usd,
                    });
                }
            }
        }

        top_busted.sort_by(|a, b| {
            b.wasted_cost_usd
                .partial_cmp(&a.wasted_cost_usd)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        top_busted.truncate(15);

        let overall_cache_hit_rate = if total_in > 0 {
            (total_cached as f64 / total_in as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };

        Ok(FleetCacheSummary {
            analyzed_runs: runs.len(),
            runs_with_busts,
            total_busts,
            total_wasted_tokens,
            total_wasted_cost_usd: total_wasted_cost,
            overall_cache_hit_rate,
            busts_by_cause,
            top_busted_runs: top_busted,
        })
    }

    pub fn diff_trajectories(&self, run_a_id: &str, run_b_id: &str) -> Result<TrajectoryDiff> {
        let a = self.get_run_detail(run_a_id)?;
        let b = self.get_run_detail(run_b_id)?;
        compute_trajectory_diff(a.run, &a.steps, b.run, &b.steps)
    }

    pub fn diverge(&self, pass_run_id: &str, fail_run_id: &str) -> Result<DivergenceReport> {
        let diff = self.diff_trajectories(pass_run_id, fail_run_id)?;
        let (diverged_at_row, pass_step, fail_step, summary) = match diff.first_divergence_row {
            Some(idx) => {
                let row = &diff.rows[idx];
                let summary = format!(
                    "Diverged at aligned row #{idx} ({:?}): {}",
                    row.op, row.detail
                );
                (Some(idx), row.left.clone(), row.right.clone(), summary)
            }
            None => (
                None,
                None,
                None,
                "Trajectories have identical step sequences and outputs.".into(),
            ),
        };
        Ok(DivergenceReport {
            pass_run_id: pass_run_id.to_string(),
            fail_run_id: fail_run_id.to_string(),
            diverged_at_row,
            pass_step,
            fail_step,
            summary,
            diff,
        })
    }

    pub fn top_errors(
        &self,
        dataset: Option<&str>,
        task_id: Option<&str>,
        limit: u32,
    ) -> Result<Vec<ErrorCluster>> {
        let conn = self.conn.lock();
        let mut cohort_clauses: Vec<String> = Vec::new();
        let mut cohort_binds: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(ds) = dataset {
            cohort_clauses.push(format!("r.dataset = ?{}", cohort_binds.len() + 1));
            cohort_binds.push(ds.to_string().into());
        }
        if let Some(tid) = task_id {
            cohort_clauses.push(format!("r.task_id = ?{}", cohort_binds.len() + 1));
            cohort_binds.push(tid.to_string().into());
        }

        // True cohort denominator: all ERROR runs in the cohort (even those without step errors)
        let mut fail_count_clauses = cohort_clauses.clone();
        fail_count_clauses.push("r.status = 'ERROR'".to_string());
        let fail_count_sql = format!(
            "SELECT COUNT(*) FROM runs r WHERE {}",
            fail_count_clauses.join(" AND ")
        );
        let cohort_fail_runs: i64 = conn.query_row(
            &fail_count_sql,
            rusqlite::params_from_iter(cohort_binds.iter()),
            |r| r.get(0),
        )?;

        let mut step_clauses = cohort_clauses;
        step_clauses.push("(s.status = 'ERROR' OR NULLIF(TRIM(s.error_message), '') IS NOT NULL)".to_string());

        let sql = format!(
            "SELECT r.run_id, r.status, COALESCE(NULLIF(TRIM(s.tool_name), ''), s.name),
                    COALESCE(NULLIF(TRIM(s.error_message), ''), NULLIF(TRIM(s.output_text), ''), 'Unknown error')
             FROM steps s
             JOIN runs r ON r.run_id = s.run_id
             WHERE {}",
            step_clauses.join(" AND ")
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(cohort_binds.iter()), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;

        struct Acc {
            occ: usize,
            fail_runs: HashSet<String>,
            pass_runs: HashSet<String>,
            samples: Vec<String>,
        }
        let mut clusters: HashMap<(String, String), Acc> = HashMap::new();

        for row in rows {
            let (run_id, run_status, tool, raw_err) = row?;
            let sig = normalize_error_signature(&raw_err);
            let parsed_status = RunStatus::from_str_lossy(&run_status);
            let acc = clusters.entry((tool, sig)).or_insert_with(|| Acc {
                occ: 0,
                fail_runs: HashSet::new(),
                pass_runs: HashSet::new(),
                samples: Vec::new(),
            });
            acc.occ += 1;
            match parsed_status {
                RunStatus::Error => {
                    acc.fail_runs.insert(run_id.clone());
                }
                RunStatus::Ok => {
                    acc.pass_runs.insert(run_id.clone());
                }
                _ => {}
            }
            if acc.samples.len() < 5 && !acc.samples.contains(&run_id) {
                acc.samples.push(run_id);
            }
        }

        let denom = (cohort_fail_runs.max(1)) as f64;
        let mut out: Vec<ErrorCluster> = clusters
            .into_iter()
            .map(|((tool_name, error_signature), acc)| ErrorCluster {
                tool_name,
                error_signature,
                occurrence_count: acc.occ,
                failing_run_count: acc.fail_runs.len(),
                passing_run_count: acc.pass_runs.len(),
                failing_run_rate: (acc.fail_runs.len() as f64 / denom).clamp(0.0, 1.0),
                sample_run_ids: acc.samples,
            })
            .collect();

        out.sort_by(|a, b| {
            b.failing_run_count
                .cmp(&a.failing_run_count)
                .then_with(|| b.occurrence_count.cmp(&a.occurrence_count))
        });
        out.truncate(limit.clamp(1, 200) as usize);
        Ok(out)
    }

    /// Zero-copy Copy-on-Write (CoW) branch of `parent_run_id` at `at_step`.
    /// Clones step metadata up to `at_step` and increments `prefix_blocks.ref_count`
    /// with **zero** new prefix bytes written on disk. Reconstructs the exact prompt
    /// state (including tool-call-only assistant messages and post-LLM tool outputs)
    /// and collects remaining tool replay cassettes.
    pub fn fork_run(
        &self,
        parent_run_id: &str,
        at_step: u32,
        child_run_id_opt: Option<String>,
    ) -> Result<ForkResult> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = Utc::now();

        let parent = tx
            .query_row(
                "SELECT project, dataset, task_id, name, model, tags_json, metadata_json
                 FROM runs WHERE run_id = ?1",
                params![parent_run_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<String>>(1)?,
                        r.get::<_, Option<String>>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, Option<String>>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                    ))
                },
            )
            .optional()?
            .ok_or_else(|| RolloutError::NotFound(format!("run {parent_run_id}")))?;

        let all_steps = load_steps_for_run(&tx, parent_run_id)?;
        let max_step_idx = all_steps.iter().map(|s| s.step_index).max();
        let Some(max_idx) = max_step_idx else {
            return Err(RolloutError::InvalidInput(format!(
                "run {parent_run_id} has no steps to fork"
            )));
        };
        if at_step > max_idx {
            return Err(RolloutError::InvalidInput(format!(
                "fork step {at_step} exceeds max step_index {max_idx} of run {parent_run_id}"
            )));
        }

        let kept: Vec<&StepRecord> = all_steps
            .iter()
            .filter(|s| s.step_index <= at_step)
            .collect();
        if kept.is_empty() {
            return Err(RolloutError::InvalidInput(format!(
                "run {parent_run_id} has no steps at or before step {at_step}"
            )));
        }

        let child_run_id = child_run_id_opt
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                format!(
                    "fork_{}_{}",
                    at_step,
                    &Uuid::new_v4().simple().to_string()[..12]
                )
            });
        let child_name = format!("{} (fork@{})", parent.3, at_step);

        let mut error_count: i64 = 0;
        let mut total_in: i64 = 0;
        let mut total_out: i64 = 0;
        let mut total_cached: i64 = 0;
        let mut total_cost: f64 = 0.0;
        let mut total_dur: i64 = 0;
        for s in &kept {
            if s.status == RunStatus::Error || s.error_message.is_some() {
                error_count = error_count
                    .checked_add(1)
                    .ok_or_else(|| RolloutError::InvalidInput("error_count overflow".into()))?;
            }
            total_in = total_in
                .checked_add(s.input_tokens as i64)
                .ok_or_else(|| RolloutError::InvalidInput("total_input_tokens overflow".into()))?;
            total_out = total_out
                .checked_add(s.output_tokens as i64)
                .ok_or_else(|| RolloutError::InvalidInput("total_output_tokens overflow".into()))?;
            total_cached = total_cached
                .checked_add(s.cached_tokens as i64)
                .ok_or_else(|| RolloutError::InvalidInput("total_cached_tokens overflow".into()))?;
            total_cost += s.cost_usd;
            let dur_i64 = i64::try_from(s.duration_ms)
                .map_err(|_| RolloutError::InvalidInput("duration_ms exceeds i64::MAX".into()))?;
            total_dur = total_dur
                .checked_add(dur_i64)
                .ok_or_else(|| RolloutError::InvalidInput("total_duration_ms overflow".into()))?;
        }

        tx.execute(
            "INSERT INTO runs (
                run_id, project, dataset, task_id, name, model, status, reward,
                parent_run_id, fork_step, step_count, error_count,
                total_input_tokens, total_output_tokens, total_cached_tokens,
                total_cost_usd, total_duration_ms, tags_json, metadata_json,
                started_at, created_at
            ) VALUES (?1,?2,?3,?4,?5,?6,'RUNNING',NULL,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)",
            params![
                &child_run_id,
                &parent.0,
                &parent.1,
                &parent.2,
                &child_name,
                &parent.4,
                parent_run_id,
                at_step as i64,
                kept.len() as i64,
                error_count,
                total_in,
                total_out,
                total_cached,
                total_cost,
                total_dur,
                &parent.5,
                &parent.6,
                now.to_rfc3339(),
                now.to_rfc3339(),
            ],
        )?;

        let mut span_remap: HashMap<String, String> = HashMap::new();
        for s in &kept {
            span_remap.insert(s.span_id.clone(), format!("sp_{}", Uuid::new_v4().simple()));
        }

        let mut inc_ref = tx.prepare_cached(
            "UPDATE prefix_blocks SET ref_count = ref_count + 1 WHERE block_hash = ?1",
        )?;
        let mut copy_stmt = tx.prepare_cached(
            "INSERT INTO steps (
                span_id, run_id, parent_span_id, step_index, kind, name, status,
                model, tool_name, prefix_hash, tools_schema_hash,
                block_hashes_json, prefix_chain_json, raw_message_bytes,
                input_text, output_text, tool_calls_json, error_message,
                input_tokens, output_tokens, cached_tokens, cost_usd, duration_ms,
                started_at, token_ids_blob, logprobs_blob, loss_mask_blob, metadata_json
            )
            SELECT
                ?1, ?2, ?3, step_index, kind, name, status,
                model, tool_name, prefix_hash, tools_schema_hash,
                block_hashes_json, prefix_chain_json, raw_message_bytes,
                input_text, output_text, tool_calls_json, error_message,
                input_tokens, output_tokens, cached_tokens, cost_usd, duration_ms,
                started_at, token_ids_blob, logprobs_blob, loss_mask_blob, metadata_json
            FROM steps WHERE span_id = ?4",
        )?;

        let mut copy_emb_stmt = tx.prepare_cached(
            "INSERT INTO step_embeddings (span_id, run_id, dim, scale, vec_i8, source)
             SELECT ?1, ?2, dim, scale, vec_i8, source
             FROM step_embeddings WHERE span_id = ?3",
        )?;

        for s in &kept {
            let new_span = &span_remap[&s.span_id];
            let new_parent = s
                .parent_span_id
                .as_ref()
                .and_then(|p| span_remap.get(p))
                .cloned();
            copy_stmt.execute(params![new_span, &child_run_id, &new_parent, &s.span_id])?;
            copy_emb_stmt.execute(params![new_span, &child_run_id, &s.span_id])?;
            for h in &s.block_hashes {
                inc_ref.execute(params![h])?;
            }
            if let Some(sh) = &s.tools_schema_hash {
                inc_ref.execute(params![sh])?;
            }
        }
        drop(inc_ref);
        drop(copy_stmt);
        drop(copy_emb_stmt);

        let fork_id = format!("fk_{}", Uuid::new_v4().simple());
        tx.execute(
            "INSERT INTO forks (fork_id, parent_run_id, child_run_id, fork_step, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                &fork_id,
                parent_run_id,
                &child_run_id,
                at_step as i64,
                now.to_rfc3339()
            ],
        )?;

        // Reconstruct full prompt state at `at_step`:
        // 1. Last LLM step's `input_messages`
        // 2. Its assistant turn whenever `output_text.is_some() || !tool_calls.is_empty()`
        // 3. Any `Tool`/`Mcp` step outputs occurring AFTER that LLM step up through `at_step`
        let last_llm_pos = kept
            .iter()
            .rposition(|s| !s.input_messages.is_empty());
        let mut reconstructed_messages = last_llm_pos
            .map(|p| kept[p].input_messages.clone())
            .unwrap_or_default();
        let tools_schema = last_llm_pos.and_then(|p| kept[p].tools_schema.clone());
        if let Some(p) = last_llm_pos {
            let llm = kept[p];
            if llm.output_text.is_some() || !llm.tool_calls.is_empty() {
                reconstructed_messages.push(Message {
                    role: "assistant".into(),
                    content: llm.output_text.clone().unwrap_or_default(),
                    name: None,
                    tool_call_id: None,
                    tool_calls: llm.tool_calls.clone(),
                });
            }
            for post_step in &kept[p + 1..] {
                if matches!(post_step.kind, StepKind::Tool | StepKind::Mcp) {
                    let content = post_step
                        .output_text
                        .clone()
                        .or_else(|| post_step.error_message.clone())
                        .unwrap_or_default();
                    reconstructed_messages.push(Message {
                        role: "tool".into(),
                        content,
                        name: post_step.tool_name.clone().or_else(|| Some(post_step.name.clone())),
                        tool_call_id: None,
                        tool_calls: vec![],
                    });
                }
            }
        }

        let tool_cassettes: Vec<ToolCassette> = all_steps
            .iter()
            .filter(|s| s.step_index > at_step && matches!(s.kind, StepKind::Tool | StepKind::Mcp))
            .map(|s| ToolCassette {
                step_index: s.step_index,
                tool_name: s.tool_name.clone().unwrap_or_else(|| s.name.clone()),
                input_text: s.input_text.clone(),
                output_text: s.output_text.clone(),
                status: s.status,
                error_message: s.error_message.clone(),
            })
            .collect();

        tx.commit()?;
        drop(conn);

        let child_detail = self.get_run_detail(&child_run_id)?;
        Ok(ForkResult {
            fork: ForkRecord {
                fork_id,
                parent_run_id: parent_run_id.to_string(),
                child_run_id,
                fork_step: at_step,
                created_at: now,
            },
            child_run: child_detail.run,
            reconstructed_messages,
            tools_schema,
            tool_cassettes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{IngestRunRequest, StepInput};
    use serde_json::json;

    fn msg(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_calls: vec![],
        }
    }

    fn llm_step(idx: u32, messages: Vec<Message>, tools: Option<Value>, cached: u32) -> StepInput {
        StepInput {
            span_id: None,
            parent_span_id: None,
            step_index: idx,
            kind: StepKind::Llm,
            name: format!("llm_{idx}"),
            status: RunStatus::Ok,
            model: Some("claude-sonnet-4".into()),
            tool_name: None,
            input_messages: messages,
            tools_schema: tools,
            input_text: None,
            output_text: Some(format!("reply_{idx}")),
            tool_calls: vec![],
            error_message: None,
            input_tokens: 4000,
            output_tokens: 200,
            cached_tokens: cached,
            cost_usd: 0.02,
            duration_ms: 500,
            started_at: None,
            token_ids: None,
            logprobs: None,
            loss_mask: None,
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn analyzes_all_cache_bust_causes_developer_role_truncation_and_fleet_summary() {
        let store = RolloutStore::open_in_memory().unwrap();
        let tools_a = json!([{"name": "bash"}, {"name": "read_file"}]);
        let tools_reordered = json!([{"name": "read_file"}, {"name": "bash"}]);
        let tools_changed = json!([{"name": "read_file"}, {"name": "bash"}, {"name": "web_search"}]);

        let sys_t1 = msg("developer", "You are a coding agent. Current time: 2026-12-27T10:00:00+05:30");
        let sys_ts = msg("developer", "You are a coding agent. Current time: 2026-12-27T10:01:30+05:30");
        let sys_mut = msg("developer", "You are a completely rewritten SQL agent.");
        let u1 = msg("user", "Fix bug #1");
        let a1 = msg("assistant", "Checking logs");
        let u1_mut = msg("user", "REWRITTEN HISTORY");

        let steps = vec![
            llm_step(0, vec![sys_t1.clone(), u1.clone()], Some(tools_a.clone()), 0),
            llm_step(1, vec![sys_t1.clone(), u1.clone(), a1.clone()], Some(tools_a.clone()), 3800),
            llm_step(2, vec![sys_t1.clone(), u1.clone(), a1.clone()], Some(tools_reordered), 0),
            llm_step(3, vec![sys_t1.clone(), u1.clone(), a1.clone()], Some(tools_changed.clone()), 0),
            llm_step(4, vec![sys_ts.clone(), u1.clone(), a1.clone()], Some(tools_changed.clone()), 0),
            llm_step(5, vec![sys_mut.clone(), u1.clone(), a1.clone()], Some(tools_changed.clone()), 0),
            llm_step(6, vec![sys_mut.clone(), u1_mut.clone(), a1.clone()], Some(tools_changed.clone()), 100),
            // Turn 7: history truncation (3 -> 2 messages)
            llm_step(7, vec![sys_mut.clone(), u1_mut.clone()], Some(tools_changed.clone()), 100),
            // Turn 8: system/developer prompt removed completely
            llm_step(8, vec![u1_mut.clone()], Some(tools_changed), 0),
        ];

        store
            .ingest_run(IngestRunRequest {
                run_id: Some("run_cache_test".into()),
                project: "p".into(),
                dataset: None,
                task_id: None,
                name: None,
                model: None,
                status: None,
                reward: None,
                parent_run_id: None,
                fork_step: None,
                tags: BTreeMap::new(),
                metadata: BTreeMap::new(),
                started_at: None,
                steps,
            })
            .unwrap();

        let report = store.analyze_cache("run_cache_test").unwrap();
        assert_eq!(report.total_llm_turns, 9);
        assert_eq!(report.clean_hits, 1);
        assert_eq!(report.bust_count, 7);
        assert_eq!(report.turns[0].cause, CacheBustCause::InitialTurn);
        assert_eq!(report.turns[1].cause, CacheBustCause::CleanPrefixHit);
        assert_eq!(report.turns[2].cause, CacheBustCause::ToolSchemaReordered);
        assert_eq!(report.turns[3].cause, CacheBustCause::ToolSchemaChanged);
        assert_eq!(report.turns[4].cause, CacheBustCause::TimestampInjected);
        assert_eq!(report.turns[5].cause, CacheBustCause::SystemPromptChanged);
        assert_eq!(report.turns[6].cause, CacheBustCause::HistoryMutated);
        assert_eq!(report.turns[7].cause, CacheBustCause::HistoryMutated);
        assert_eq!(report.turns[8].cause, CacheBustCause::SystemPromptChanged);
        assert!(report.total_wasted_cost_usd > 0.0);

        let fleet = store.fleet_cache_summary(50).unwrap();
        assert_eq!(fleet.runs_with_busts, 1);
        assert_eq!(fleet.total_busts, 7);
    }

    #[test]
    fn cow_fork_refcount_lifecycle_tool_outputs_and_out_of_range() {
        let store = RolloutStore::open_in_memory().unwrap();
        let sys = msg("system", "Long prompt ".repeat(100).as_str());
        let u1 = msg("user", "Run pytest");
        let tools = json!([{"name": "bash"}]);

        // Step 0: tool-call-only LLM step (output_text: None, tool_calls non-empty)
        let mut s0 = llm_step(0, vec![sys.clone(), u1.clone()], Some(tools.clone()), 0);
        s0.output_text = None;
        s0.tool_calls = vec![ToolCall {
            id: "tc_1".into(),
            name: "bash".into(),
            arguments: json!({"cmd": "pytest"}),
        }];

        // Step 1: Tool output
        let mut s1 = llm_step(1, vec![], None, 0);
        s1.kind = StepKind::Tool;
        s1.name = "bash".into();
        s1.tool_name = Some("bash".into());
        s1.output_text = Some("exit 0: 12 passed".into());

        // Step 2: Later tool step (becomes cassette when forking at step 1)
        let mut s2 = llm_step(2, vec![], None, 0);
        s2.kind = StepKind::Tool;
        s2.name = "git_diff".into();
        s2.tool_name = Some("git_diff".into());
        s2.output_text = Some("diff --git a/x b/x".into());

        store
            .ingest_run(IngestRunRequest {
                run_id: Some("parent_1".into()),
                project: "swe".into(),
                dataset: Some("d1".into()),
                task_id: Some("t1".into()),
                name: Some("agent_run".into()),
                model: Some("gpt-4o".into()),
                status: Some(RunStatus::Ok),
                reward: Some(1.0),
                parent_run_id: None,
                fork_step: None,
                tags: BTreeMap::new(),
                metadata: BTreeMap::new(),
                started_at: None,
                steps: vec![s0, s1, s2],
            })
            .unwrap();

        // Out-of-range fork step rejected
        assert!(store.fork_run("parent_1", 99, None).is_err());

        let before = store.storage_stats().unwrap();
        let forked = store.fork_run("parent_1", 1, None).unwrap();
        let after = store.storage_stats().unwrap();

        assert_eq!(before.unique_prefix_blocks, after.unique_prefix_blocks);
        assert_eq!(before.compressed_block_bytes, after.compressed_block_bytes);
        // Reconstructed messages: sys, user, assistant(tool_calls), tool("exit 0: 12 passed")
        assert_eq!(forked.reconstructed_messages.len(), 4);
        assert_eq!(forked.reconstructed_messages[2].role, "assistant");
        assert_eq!(forked.reconstructed_messages[2].tool_calls.len(), 1);
        assert_eq!(forked.reconstructed_messages[3].role, "tool");
        assert_eq!(forked.reconstructed_messages[3].content, "exit 0: 12 passed");
        assert_eq!(forked.tool_cassettes.len(), 1);
        assert_eq!(forked.tool_cassettes[0].tool_name, "git_diff");

        // Delete parent -> child still loads cleanly with intact messages & tools_schema!
        assert!(store.delete_run("parent_1").unwrap());
        let child = store.get_run_detail(&forked.fork.child_run_id).unwrap();
        assert_eq!(child.steps[0].input_messages.len(), 2);
        assert_eq!(child.steps[0].tools_schema, Some(tools));

        // Delete child -> all prefix blocks drop to 0 and are cleaned up!
        assert!(store.delete_run(&forked.fork.child_run_id).unwrap());
        let final_stats = store.storage_stats().unwrap();
        assert_eq!(final_stats.unique_prefix_blocks, 0);
        assert_eq!(final_stats.total_block_references, 0);
    }

    #[test]
    fn lcs_diff_detects_input_arg_changes_and_diverge_and_top_errors() {
        let store = RolloutStore::open_in_memory().unwrap();
        let mk_tool = |idx: u32, name: &str, inp: &str, status: RunStatus, err: Option<&str>| StepInput {
            span_id: None,
            parent_span_id: None,
            step_index: idx,
            kind: StepKind::Tool,
            name: name.into(),
            status,
            model: None,
            tool_name: Some(name.into()),
            input_messages: vec![],
            tools_schema: None,
            input_text: Some(inp.into()),
            output_text: Some(format!("{name}_out")),
            tool_calls: vec![],
            error_message: err.map(str::to_string),
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: 0,
            cost_usd: 0.0,
            duration_ms: 50,
            started_at: None,
            token_ids: None,
            logprobs: None,
            loss_mask: None,
            metadata: BTreeMap::new(),
        };

        store
            .ingest_run(IngestRunRequest {
                run_id: Some("pass_run".into()),
                project: "swe".into(),
                dataset: Some("bench".into()),
                task_id: Some("task_1".into()),
                name: Some("pass".into()),
                model: Some("gpt-4o".into()),
                status: Some(RunStatus::Ok),
                reward: Some(1.0),
                parent_run_id: None,
                fork_step: None,
                tags: BTreeMap::new(),
                metadata: BTreeMap::new(),
                started_at: None,
                steps: vec![
                    mk_tool(0, "read_file", "auth.rs", RunStatus::Ok, None),
                    mk_tool(1, "edit_file", "auth.rs:10", RunStatus::Ok, None),
                    mk_tool(2, "pytest", "-q", RunStatus::Ok, None),
                ],
            })
            .unwrap();

        store
            .ingest_run(IngestRunRequest {
                run_id: Some("fail_run".into()),
                project: "swe".into(),
                dataset: Some("bench".into()),
                task_id: Some("task_1".into()),
                name: Some("fail".into()),
                model: Some("gpt-4o".into()),
                status: Some(RunStatus::Error),
                reward: Some(0.0),
                parent_run_id: None,
                fork_step: None,
                tags: BTreeMap::new(),
                metadata: BTreeMap::new(),
                started_at: None,
                steps: vec![
                    // Different input_text arg -> must be marked MODIFIED even though output is same!
                    mk_tool(0, "read_file", "wrong_file.rs", RunStatus::Ok, None),
                    mk_tool(1, "bash", "rm -rf", RunStatus::Error, Some("TimeoutError at line 42")),
                    mk_tool(2, "pytest", "-q", RunStatus::Error, Some("AssertionError at line 99")),
                ],
            })
            .unwrap();

        let div = store.diverge("pass_run", "fail_run").unwrap();
        assert_eq!(div.diverged_at_row, Some(0));
        assert_eq!(div.diff.rows[0].op, DiffOp::Modified);
        assert!(div.diff.rows[0].detail.contains("input/args"));

        let errs = store.top_errors(Some("bench"), None, 10).unwrap();
        assert_eq!(errs.len(), 2);
        assert_eq!(errs[0].failing_run_count, 1);
    }
}
