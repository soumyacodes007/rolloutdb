use crate::error::{Result, RolloutError};
use crate::merkle::{
    compress_bytes, decompress_bytes, plan_merkle_prefix, MAX_BLOCK_RAW_BYTES,
};
use crate::models::{
    EvalRecord, FtsHit, IngestRunRequest, Message, RunDetail, RunFilter, RunStatus, RunSummary,
    StepInput, StepKind, StepRecord, StorageStats, ToolCall,
};
use crate::schema::init_schema;
use crate::token_codec::{
    decode_logprobs, decode_loss_mask, decode_token_ids, encode_logprobs, encode_loss_mask,
    encode_token_ids,
};
use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use rolloutdb_redact::RunPlaceholderState;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, TransactionBehavior};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use uuid::Uuid;

pub struct RolloutStore {
    pub(crate) conn: Mutex<Connection>,
    /// Dedicated read-only connection for file-backed stores so arbitrary read-only SQL queries
    /// never block concurrent WAL writers and are enforced read-only at the SQLite file-open layer.
    pub(crate) ro_conn: Option<Mutex<Connection>>,
    /// Bounded per-run ephemeral BLAKE3 placeholder state for consistent multi-turn redaction
    /// across proxy & `append_step` calls (stores zero raw secrets even in memory).
    pub(crate) redact_states: Mutex<HashMap<String, RunPlaceholderState>>,
}

impl RolloutStore {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(&path)?;
        init_schema(&conn)?;
        let ro = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        ro.execute_batch("PRAGMA busy_timeout = 5000; PRAGMA query_only = ON;")?;
        Ok(Self {
            conn: Mutex::new(conn),
            ro_conn: Some(Mutex::new(ro)),
            redact_states: Mutex::new(HashMap::new()),
        })
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        init_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            ro_conn: None,
            redact_states: Mutex::new(HashMap::new()),
        })
    }

    /// Ingest a full trajectory run atomically inside an `IMMEDIATE` SQLite WAL transaction,
    /// deduplicating all prompt messages & tool schemas through the BLAKE3 Merkle prefix store
    /// and packing exact token IDs, f16 logprobs, and loss masks.
    ///
    /// Note: Re-ingesting an existing `run_id` replaces the run and cascades its old steps/evals.
    pub fn ingest_run(&self, req: IngestRunRequest) -> Result<RunSummary> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut known_blocks = HashSet::new();
        let summary = ingest_run_tx(&tx, req, &mut known_blocks)?;
        tx.commit()?;
        Ok(summary)
    }

    /// Atomically ingest a batch of runs inside a single `IMMEDIATE` transaction with
    /// cross-run Merkle prefix block caching (eliminates redundant zstd work across runs).
    pub fn ingest_runs_batch(&self, reqs: Vec<IngestRunRequest>) -> Result<Vec<RunSummary>> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut known_blocks = HashSet::new();
        let mut out = Vec::with_capacity(reqs.len());
        for req in reqs {
            out.push(ingest_run_tx(&tx, req, &mut known_blocks)?);
        }
        tx.commit()?;
        Ok(out)
    }

    /// Append a single step to an existing run (creating the run if absent) and update aggregates.
    pub fn append_step(&self, run_id: &str, project: &str, step: StepInput) -> Result<String> {
        self.append_step_impl(run_id, project, step, false)
    }

    /// Append a single step while atomically assigning `step_index = COALESCE(MAX(step_index) + 1, 0)`
    /// inside the same `IMMEDIATE` transaction (eliminates concurrent proxy `step_index` races
    /// and avoids reloading the full run history on every turn).
    pub fn append_step_auto_index(
        &self,
        run_id: &str,
        project: &str,
        step: StepInput,
    ) -> Result<(String, u32)> {
        let mut s = step;
        let run_id_trimmed = run_id.trim();
        if run_id_trimmed.is_empty() {
            return Err(RolloutError::InvalidInput("run_id cannot be empty".into()));
        }
        let project = if project.trim().is_empty() {
            "default"
        } else {
            project.trim()
        };
        validate_finite("step.cost_usd", s.cost_usd)?;
        let step_dur_i64 = u64_to_i64("step.duration_ms", s.duration_ms)?;

        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let next_idx: i64 = tx.query_row(
            "SELECT COALESCE(MAX(step_index) + 1, 0) FROM steps WHERE run_id = ?1",
            params![run_id_trimmed],
            |r| r.get(0),
        )?;
        let assigned_idx = u32::try_from(next_idx.max(0))
            .map_err(|_| RolloutError::InvalidInput("step_index overflow".into()))?;
        s.step_index = assigned_idx;

        let span_id = append_step_in_tx(&tx, run_id_trimmed, project, &s, step_dur_i64)?;
        tx.commit()?;
        Ok((span_id, assigned_idx))
    }

    fn append_step_impl(
        &self,
        run_id: &str,
        project: &str,
        step: StepInput,
        _auto: bool,
    ) -> Result<String> {
        let run_id = run_id.trim();
        if run_id.is_empty() {
            return Err(RolloutError::InvalidInput("run_id cannot be empty".into()));
        }
        let project = if project.trim().is_empty() {
            "default"
        } else {
            project.trim()
        };
        validate_finite("step.cost_usd", step.cost_usd)?;
        let step_dur_i64 = u64_to_i64("step.duration_ms", step.duration_ms)?;

        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let span_id = append_step_in_tx(&tx, run_id, project, &step, step_dur_i64)?;
        tx.commit()?;
        Ok(span_id)
    }

    pub fn update_run_reward(&self, run_id: &str, reward: Option<f64>) -> Result<bool> {
        if let Some(r) = reward {
            validate_finite("reward", r)?;
        }
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let affected = tx.execute(
            "UPDATE runs SET reward = ?1 WHERE run_id = ?2",
            params![reward, run_id],
        )?;
        tx.commit()?;
        Ok(affected > 0)
    }

    pub fn update_run_status(&self, run_id: &str, status: RunStatus) -> Result<bool> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let affected = tx.execute(
            "UPDATE runs SET status = ?1 WHERE run_id = ?2",
            params![status.as_str(), run_id],
        )?;
        tx.commit()?;
        Ok(affected > 0)
    }

    pub fn add_eval(
        &self,
        run_id: &str,
        name: &str,
        score: f64,
        passed: bool,
        reason: Option<String>,
    ) -> Result<EvalRecord> {
        validate_finite("eval.score", score)?;
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let exists: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM runs WHERE run_id = ?1)",
            params![run_id],
            |r| r.get(0),
        )?;
        if !exists {
            return Err(RolloutError::NotFound(format!("run {run_id}")));
        }
        let eval_id = format!("eval_{}", Uuid::new_v4().simple());
        let now = Utc::now();
        tx.execute(
            "INSERT INTO evals (eval_id, run_id, name, score, passed, reason, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                &eval_id,
                run_id,
                name,
                score,
                if passed { 1 } else { 0 },
                &reason,
                now.to_rfc3339()
            ],
        )?;
        tx.commit()?;
        Ok(EvalRecord {
            eval_id,
            run_id: run_id.to_string(),
            name: name.to_string(),
            score,
            passed,
            reason,
            created_at: now,
        })
    }

    /// Full-text BM25 search across step names, tools, input/output text, and error messages.
    pub fn search_steps_fts(&self, query: &str, limit: u32) -> Result<Vec<FtsHit>> {
        let Some(sanitized) = crate::search::sanitize_fts_query(query) else {
            return Ok(Vec::new());
        };
        let lim = limit.clamp(1, 500) as i64;
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT span_id, run_id, name, NULLIF(tool_name, ''),
                    snippet(steps_fts, -1, '[', ']', '...', 18),
                    bm25(steps_fts)
             FROM steps_fts
             WHERE steps_fts MATCH ?1
             ORDER BY bm25(steps_fts) ASC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![&sanitized, lim], |r| {
            Ok(FtsHit {
                span_id: r.get(0)?,
                run_id: r.get(1)?,
                name: r.get(2)?,
                tool_name: r.get(3)?,
                snippet: r.get(4)?,
                bm25_score: r.get(5)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Internal helper used by exports, GRPO/DPO mining, and `seq_match` that does NOT
    /// silently truncate to 100/1000 runs unless an explicit `limit` is provided on `filter`.
    pub(crate) fn list_runs_internal(
        &self,
        filter: &RunFilter,
        default_cap: Option<usize>,
    ) -> Result<(Vec<RunSummary>, bool)> {
        let conn = self.conn.lock();
        let mut clauses: Vec<String> = Vec::new();
        let mut bind_values: Vec<rusqlite::types::Value> = Vec::new();

        if let Some(p) = &filter.project {
            clauses.push(format!("r.project = ?{}", bind_values.len() + 1));
            bind_values.push(p.clone().into());
        }
        if let Some(d) = &filter.dataset {
            clauses.push(format!("r.dataset = ?{}", bind_values.len() + 1));
            bind_values.push(d.clone().into());
        }
        if let Some(t) = &filter.task_id {
            clauses.push(format!("r.task_id = ?{}", bind_values.len() + 1));
            bind_values.push(t.clone().into());
        }
        if let Some(st) = filter.status {
            clauses.push(format!("r.status = ?{}", bind_values.len() + 1));
            bind_values.push(st.as_str().to_string().into());
        }
        if let Some(m) = &filter.model {
            clauses.push(format!("r.model = ?{}", bind_values.len() + 1));
            bind_values.push(m.clone().into());
        }
        if let Some(min_r) = filter.min_reward {
            validate_finite("filter.min_reward", min_r)?;
            clauses.push(format!("r.reward >= ?{}", bind_values.len() + 1));
            bind_values.push(min_r.into());
        }
        if let Some(max_r) = filter.max_reward {
            validate_finite("filter.max_reward", max_r)?;
            clauses.push(format!("r.reward <= ?{}", bind_values.len() + 1));
            bind_values.push(max_r.into());
        }
        if let Some(tool) = &filter.tool_name {
            clauses.push(format!(
                "EXISTS(SELECT 1 FROM steps s WHERE s.run_id = r.run_id AND s.tool_name = ?{})",
                bind_values.len() + 1
            ));
            bind_values.push(tool.clone().into());
        }
        if let Some(q) = &filter.search {
            let trimmed = q.trim();
            if !trimmed.is_empty() {
                let idx = bind_values.len() + 1;
                let escaped = escape_like_pattern(trimmed);
                let like = format!("%{escaped}%");
                clauses.push(format!(
                    "(r.name LIKE ?{idx} ESCAPE '\\' OR r.run_id LIKE ?{idx} ESCAPE '\\' \
                     OR COALESCE(r.task_id,'') LIKE ?{idx} ESCAPE '\\' \
                     OR EXISTS(SELECT 1 FROM steps s WHERE s.run_id = r.run_id AND (\
                        COALESCE(s.input_text,'') LIKE ?{idx} ESCAPE '\\' \
                        OR COALESCE(s.output_text,'') LIKE ?{idx} ESCAPE '\\' \
                        OR COALESCE(s.error_message,'') LIKE ?{idx} ESCAPE '\\' \
                        OR COALESCE(s.tool_name,'') LIKE ?{idx} ESCAPE '\\')))"
                ));
                bind_values.push(like.into());
            }
        }

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };
        let eff_limit = filter.limit.map(|l| l as usize).or(default_cap);
        let offset = filter.offset.unwrap_or(0) as i64;

        let tail_sql = if let Some(cap) = eff_limit {
            let lim_idx = bind_values.len() + 1;
            let off_idx = bind_values.len() + 2;
            // Fetch cap + 1 to detect truncation accurately
            bind_values.push(((cap as i64).saturating_add(1)).into());
            bind_values.push(offset.into());
            format!("LIMIT ?{lim_idx} OFFSET ?{off_idx}")
        } else if offset > 0 {
            let off_idx = bind_values.len() + 1;
            bind_values.push(offset.into());
            format!("LIMIT -1 OFFSET ?{off_idx}")
        } else {
            String::new()
        };

        let sql = format!(
            "SELECT r.run_id, r.project, r.dataset, r.task_id, r.name, r.model, r.status, r.reward,
                    r.parent_run_id, r.fork_step, r.step_count, r.error_count,
                    r.total_input_tokens, r.total_output_tokens, r.total_cached_tokens,
                    r.total_cost_usd, r.total_duration_ms, r.tags_json, r.metadata_json,
                    r.started_at, r.created_at
             FROM runs r
             {where_sql}
             ORDER BY r.created_at DESC
             {tail_sql}"
        );

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(bind_values.iter()), row_to_run_summary)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        let truncated = if let Some(cap) = eff_limit {
            if out.len() > cap {
                out.truncate(cap);
                true
            } else {
                false
            }
        } else {
            false
        };
        Ok((out, truncated))
    }

    pub fn list_runs(&self, filter: &RunFilter) -> Result<Vec<RunSummary>> {
        let mut bounded = filter.clone();
        bounded.limit = Some(filter.limit.unwrap_or(100).min(1000));
        let (rows, _) = self.list_runs_internal(&bounded, Some(100))?;
        Ok(rows)
    }

    pub fn get_run_detail(&self, run_id: &str) -> Result<RunDetail> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;

        let run = tx
            .query_row(
                "SELECT run_id, project, dataset, task_id, name, model, status, reward,
                        parent_run_id, fork_step, step_count, error_count,
                        total_input_tokens, total_output_tokens, total_cached_tokens,
                        total_cost_usd, total_duration_ms, tags_json, metadata_json,
                        started_at, created_at
                 FROM runs WHERE run_id = ?1",
                params![run_id],
                row_to_run_summary,
            )
            .optional()?
            .ok_or_else(|| RolloutError::NotFound(format!("run {run_id}")))?;

        let steps = load_steps_for_run(&tx, run_id)?;
        let mut eval_stmt = tx.prepare(
            "SELECT eval_id, run_id, name, score, passed, reason, created_at
             FROM evals WHERE run_id = ?1 ORDER BY created_at ASC",
        )?;
        let evals = eval_stmt
            .query_map(params![run_id], |r| {
                let ts: String = r.get(6)?;
                let created_at = parse_dt_rusqlite(&ts, 6)?;
                Ok(EvalRecord {
                    eval_id: r.get(0)?,
                    run_id: r.get(1)?,
                    name: r.get(2)?,
                    score: r.get(3)?,
                    passed: r.get::<_, i64>(4)? != 0,
                    reason: r.get(5)?,
                    created_at,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(eval_stmt);

        Ok(RunDetail { run, steps, evals })
    }

    pub fn delete_run(&self, run_id: &str) -> Result<bool> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        decrement_run_block_refs(&tx, run_id)?;
        let affected = tx.execute("DELETE FROM runs WHERE run_id = ?1", params![run_id])?;
        tx.commit()?;
        Ok(affected > 0)
    }

    pub fn storage_stats(&self) -> Result<StorageStats> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;

        let (total_runs, total_in, total_out, total_cached, total_cost, ok_runs, err_runs): (
            i64,
            i64,
            i64,
            i64,
            f64,
            i64,
            i64,
        ) = tx.query_row(
            "SELECT
                COUNT(*),
                COALESCE(SUM(total_input_tokens), 0),
                COALESCE(SUM(total_output_tokens), 0),
                COALESCE(SUM(total_cached_tokens), 0),
                COALESCE(SUM(total_cost_usd), 0.0),
                COALESCE(SUM(CASE WHEN status = 'OK' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status = 'ERROR' THEN 1 ELSE 0 END), 0)
             FROM runs",
            [],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            },
        )?;

        let (total_steps, raw_message_bytes): (i64, i64) = tx.query_row(
            "SELECT COUNT(*), COALESCE(SUM(raw_message_bytes), 0) FROM steps",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;

        let total_evals: i64 = tx.query_row("SELECT COUNT(*) FROM evals", [], |r| r.get(0))?;

        let (unique_blocks, total_refs, dedup_uncompressed, compressed_bytes): (i64, i64, i64, i64) =
            tx.query_row(
                "SELECT
                    COUNT(*),
                    COALESCE(SUM(ref_count), 0),
                    COALESCE(SUM(raw_bytes), 0),
                    COALESCE(SUM(compressed_bytes), 0)
                 FROM prefix_blocks",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )?;

        let mut dur_stmt =
            tx.prepare("SELECT total_duration_ms FROM runs ORDER BY total_duration_ms ASC")?;
        let durs: Vec<u64> = dur_stmt
            .query_map([], |r| Ok(r.get::<_, i64>(0)?.max(0) as u64))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        drop(dur_stmt);
        let p50 = percentile(&durs, 0.50);
        let p95 = percentile(&durs, 0.95);

        let dedup_ratio = if dedup_uncompressed > 0 {
            raw_message_bytes as f64 / dedup_uncompressed as f64
        } else {
            1.0
        };
        let total_compression_ratio = if compressed_bytes > 0 {
            raw_message_bytes as f64 / compressed_bytes as f64
        } else {
            1.0
        };
        let pass_rate = if total_runs > 0 {
            ok_runs as f64 / total_runs as f64
        } else {
            0.0
        };

        Ok(StorageStats {
            total_runs: total_runs.max(0) as u64,
            total_steps: total_steps.max(0) as u64,
            total_evals: total_evals.max(0) as u64,
            unique_prefix_blocks: unique_blocks.max(0) as u64,
            total_block_references: total_refs.max(0) as u64,
            raw_message_bytes: raw_message_bytes.max(0) as u64,
            dedup_uncompressed_bytes: dedup_uncompressed.max(0) as u64,
            compressed_block_bytes: compressed_bytes.max(0) as u64,
            dedup_ratio,
            total_compression_ratio,
            total_input_tokens: total_in.max(0) as u64,
            total_output_tokens: total_out.max(0) as u64,
            total_cached_tokens: total_cached.max(0) as u64,
            total_cost_usd: total_cost,
            pass_rate,
            error_run_count: err_runs.max(0) as u64,
            p50_duration_ms: p50,
            p95_duration_ms: p95,
        })
    }
}

pub(crate) fn append_step_in_tx(
    tx: &rusqlite::Transaction<'_>,
    run_id: &str,
    project: &str,
    step: &StepInput,
    step_dur_i64: i64,
) -> Result<String> {
    let now = Utc::now();
    let existing: Option<(i64, i64, i64, i64, i64, f64, i64)> = tx
        .query_row(
            "SELECT step_count, error_count, total_input_tokens, total_output_tokens,
                    total_cached_tokens, total_cost_usd, total_duration_ms
             FROM runs WHERE run_id = ?1",
            params![run_id],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            },
        )
        .optional()?;

    if existing.is_none() {
        tx.execute(
            "INSERT INTO runs (run_id, project, name, model, status, started_at, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                run_id,
                project,
                &step.name,
                &step.model,
                step.status.as_str(),
                step.started_at.unwrap_or(now).to_rfc3339(),
                now.to_rfc3339(),
            ],
        )?;
    }

    let mut known_blocks = HashSet::new();
    let span_id = insert_step_tx(tx, run_id, step, now, &mut known_blocks)?;

    let is_err: i64 = if step.status == RunStatus::Error || step.error_message.is_some() {
        1
    } else {
        0
    };
    let (sc, ec, tin, tout, tcache, tcost, tdur) = existing.unwrap_or((0, 0, 0, 0, 0, 0.0, 0));

    let next_sc = checked_i64_add("step_count", sc, 1)?;
    let next_ec = checked_i64_add("error_count", ec, is_err)?;
    let next_in = checked_i64_add("total_input_tokens", tin, step.input_tokens as i64)?;
    let next_out = checked_i64_add("total_output_tokens", tout, step.output_tokens as i64)?;
    let next_cache = checked_i64_add("total_cached_tokens", tcache, step.cached_tokens as i64)?;
    let next_dur = checked_i64_add("total_duration_ms", tdur, step_dur_i64)?;
    let next_cost = tcost + step.cost_usd;
    validate_finite("total_cost_usd", next_cost)?;

    let next_status = if step.status == RunStatus::Error {
        RunStatus::Error.as_str()
    } else {
        RunStatus::Ok.as_str()
    };

    tx.execute(
        "UPDATE runs SET
            step_count = ?1,
            error_count = ?2,
            total_input_tokens = ?3,
            total_output_tokens = ?4,
            total_cached_tokens = ?5,
            total_cost_usd = ?6,
            total_duration_ms = ?7,
            model = COALESCE(model, ?8),
            status = ?9
         WHERE run_id = ?10",
        params![
            next_sc,
            next_ec,
            next_in,
            next_out,
            next_cache,
            next_cost,
            next_dur,
            &step.model,
            next_status,
            run_id,
        ],
    )?;

    Ok(span_id)
}

pub(crate) fn ingest_run_tx(
    tx: &rusqlite::Transaction<'_>,
    req: IngestRunRequest,
    known_blocks: &mut HashSet<String>,
) -> Result<RunSummary> {
    if let Some(r) = req.reward {
        validate_finite("run.reward", r)?;
    }

    let now = Utc::now();
    let run_id = req
        .run_id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("run_{}", Uuid::new_v4().simple()));
    let started_at = req.started_at.unwrap_or(now);

    let mut error_count: u32 = 0;
    let mut total_in: u64 = 0;
    let mut total_out: u64 = 0;
    let mut total_cached: u64 = 0;
    let mut total_cost: f64 = 0.0;
    let mut total_dur: u64 = 0;
    let mut inferred_model: Option<String> = req.model.clone();

    for s in &req.steps {
        validate_finite("step.cost_usd", s.cost_usd)?;
        if s.status == RunStatus::Error || s.error_message.is_some() {
            error_count = error_count
                .checked_add(1)
                .ok_or_else(|| RolloutError::InvalidInput("error_count overflow".into()))?;
        }
        total_in = total_in
            .checked_add(s.input_tokens as u64)
            .ok_or_else(|| RolloutError::InvalidInput("total_input_tokens overflow".into()))?;
        total_out = total_out
            .checked_add(s.output_tokens as u64)
            .ok_or_else(|| RolloutError::InvalidInput("total_output_tokens overflow".into()))?;
        total_cached = total_cached
            .checked_add(s.cached_tokens as u64)
            .ok_or_else(|| RolloutError::InvalidInput("total_cached_tokens overflow".into()))?;
        total_cost += s.cost_usd;
        validate_finite("total_cost_usd", total_cost)?;
        total_dur = total_dur
            .checked_add(s.duration_ms)
            .ok_or_else(|| RolloutError::InvalidInput("total_duration_ms overflow".into()))?;
        if inferred_model.is_none() && s.model.is_some() {
            inferred_model = s.model.clone();
        }
    }

    let total_in_i64 = u64_to_i64("total_input_tokens", total_in)?;
    let total_out_i64 = u64_to_i64("total_output_tokens", total_out)?;
    let total_cached_i64 = u64_to_i64("total_cached_tokens", total_cached)?;
    let total_dur_i64 = u64_to_i64("total_duration_ms", total_dur)?;
    let step_count_u32 = u32::try_from(req.steps.len())
        .map_err(|_| RolloutError::InvalidInput("step_count exceeds u32::MAX".into()))?;

    let status = req.status.unwrap_or_else(|| {
        if error_count > 0
            && req
                .steps
                .last()
                .map(|s| s.status == RunStatus::Error)
                .unwrap_or(false)
        {
            RunStatus::Error
        } else {
            RunStatus::Ok
        }
    });
    let run_name = req.name.unwrap_or_else(|| {
        req.task_id
            .clone()
            .or_else(|| req.steps.first().map(|s| s.name.clone()))
            .unwrap_or_else(|| run_id.clone())
    });

    let tags_json = serde_json::to_string(&req.tags)?;
    let metadata_json = serde_json::to_string(&req.metadata)?;

    // Decrement existing block refcounts if replacing an existing run_id.
    let replaced = decrement_run_block_refs(tx, &run_id)?;
    if replaced {
        // Evicted hashes might no longer exist in prefix_blocks; clear cache defensively.
        known_blocks.clear();
        tx.execute("DELETE FROM runs WHERE run_id = ?1", params![&run_id])?;
    }

    tx.execute(
        "INSERT INTO runs (
            run_id, project, dataset, task_id, name, model, status, reward,
            parent_run_id, fork_step, step_count, error_count,
            total_input_tokens, total_output_tokens, total_cached_tokens,
            total_cost_usd, total_duration_ms, tags_json, metadata_json,
            started_at, created_at
        ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21)",
        params![
            &run_id,
            &req.project,
            &req.dataset,
            &req.task_id,
            &run_name,
            &inferred_model,
            status.as_str(),
            req.reward,
            &req.parent_run_id,
            req.fork_step.map(|v| v as i64),
            step_count_u32 as i64,
            error_count as i64,
            total_in_i64,
            total_out_i64,
            total_cached_i64,
            total_cost,
            total_dur_i64,
            &tags_json,
            &metadata_json,
            started_at.to_rfc3339(),
            now.to_rfc3339(),
        ],
    )?;

    for step in &req.steps {
        insert_step_tx(tx, &run_id, step, now, known_blocks)?;
    }

    Ok(RunSummary {
        run_id,
        project: req.project,
        dataset: req.dataset,
        task_id: req.task_id,
        name: run_name,
        model: inferred_model,
        status,
        reward: req.reward,
        parent_run_id: req.parent_run_id,
        fork_step: req.fork_step,
        step_count: step_count_u32,
        error_count,
        total_input_tokens: total_in,
        total_output_tokens: total_out,
        total_cached_tokens: total_cached,
        total_cost_usd: total_cost,
        total_duration_ms: total_dur,
        tags: req.tags,
        metadata: req.metadata,
        started_at,
        created_at: now,
    })
}

pub(crate) fn validate_finite(field: &str, v: f64) -> Result<()> {
    if !v.is_finite() {
        return Err(RolloutError::InvalidInput(format!(
            "{field} must be a finite number, got {v}"
        )));
    }
    Ok(())
}

pub(crate) fn u64_to_i64(field: &str, v: u64) -> Result<i64> {
    i64::try_from(v).map_err(|_| {
        RolloutError::InvalidInput(format!("{field} ({v}) exceeds SQLite i64::MAX"))
    })
}

fn checked_i64_add(field: &str, a: i64, b: i64) -> Result<i64> {
    a.checked_add(b)
        .ok_or_else(|| RolloutError::InvalidInput(format!("{field} integer overflow")))
}

fn escape_like_pattern(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            c => out.push(c),
        }
    }
    out
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(crate) fn parse_dt_rusqlite(s: &str, col_idx: usize) -> rusqlite::Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(
                col_idx,
                rusqlite::types::Type::Text,
                Box::new(e),
            )
        })
}

fn parse_json_rusqlite<T: serde::de::DeserializeOwned>(s: &str, col_idx: usize) -> rusqlite::Result<T> {
    serde_json::from_str(s).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(
            col_idx,
            rusqlite::types::Type::Text,
            Box::new(e),
        )
    })
}

fn row_to_run_summary(r: &rusqlite::Row<'_>) -> rusqlite::Result<RunSummary> {
    let status_s: String = r.get(6)?;
    let tags_s: String = r.get(17)?;
    let meta_s: String = r.get(18)?;
    let started_s: String = r.get(19)?;
    let created_s: String = r.get(20)?;
    let fork_step = match r.get::<_, Option<i64>>(9)? {
        Some(v) if v >= 0 => Some(u32::try_from(v).unwrap_or(u32::MAX)),
        Some(_) => Some(0),
        None => None,
    };
    Ok(RunSummary {
        run_id: r.get(0)?,
        project: r.get(1)?,
        dataset: r.get(2)?,
        task_id: r.get(3)?,
        name: r.get(4)?,
        model: r.get(5)?,
        status: RunStatus::from_str_lossy(&status_s),
        reward: r.get(7)?,
        parent_run_id: r.get(8)?,
        fork_step,
        step_count: r.get::<_, i64>(10)?.max(0) as u32,
        error_count: r.get::<_, i64>(11)?.max(0) as u32,
        total_input_tokens: r.get::<_, i64>(12)?.max(0) as u64,
        total_output_tokens: r.get::<_, i64>(13)?.max(0) as u64,
        total_cached_tokens: r.get::<_, i64>(14)?.max(0) as u64,
        total_cost_usd: r.get(15)?,
        total_duration_ms: r.get::<_, i64>(16)?.max(0) as u64,
        tags: parse_json_rusqlite(&tags_s, 17)?,
        metadata: parse_json_rusqlite(&meta_s, 18)?,
        started_at: parse_dt_rusqlite(&started_s, 19)?,
        created_at: parse_dt_rusqlite(&created_s, 20)?,
    })
}

/// Decrements refcounts for all prefix blocks (messages + tools_schema) referenced by `run_id`
/// and deletes ONLY affected hashes whose ref_count drops to <= 0.
/// Returns `true` if the run existed (had a row in `runs`).
fn decrement_run_block_refs(tx: &rusqlite::Transaction<'_>, run_id: &str) -> Result<bool> {
    let run_exists: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM runs WHERE run_id = ?1)",
        params![run_id],
        |r| r.get(0),
    )?;
    if !run_exists {
        return Ok(false);
    }

    let mut stmt = tx.prepare_cached(
        "SELECT block_hashes_json, tools_schema_hash FROM steps WHERE run_id = ?1",
    )?;
    let rows: Vec<(String, Option<String>)> = stmt
        .query_map(params![run_id], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    drop(stmt);

    let mut dec_counts: HashMap<String, i64> = HashMap::new();
    for (hashes_json, schema_hash) in rows {
        let hashes: Vec<String> = serde_json::from_str(&hashes_json)?;
        for h in hashes {
            *dec_counts.entry(h).or_insert(0) += 1;
        }
        if let Some(sh) = schema_hash {
            *dec_counts.entry(sh).or_insert(0) += 1;
        }
    }

    if !dec_counts.is_empty() {
        let mut upd = tx.prepare_cached(
            "UPDATE prefix_blocks SET ref_count = ref_count - ?1 WHERE block_hash = ?2",
        )?;
        let mut del = tx.prepare_cached(
            "DELETE FROM prefix_blocks WHERE block_hash = ?1 AND ref_count <= 0",
        )?;
        for (hash, count) in dec_counts {
            upd.execute(params![count, &hash])?;
            del.execute(params![&hash])?;
        }
    }
    Ok(true)
}

fn validate_rl_tensors(step: &StepInput) -> Result<()> {
    let lens: [(&str, Option<usize>); 3] = [
        ("token_ids", step.token_ids.as_ref().map(|v| v.len())),
        ("logprobs", step.logprobs.as_ref().map(|v| v.len())),
        ("loss_mask", step.loss_mask.as_ref().map(|v| v.len())),
    ];
    let mut expected: Option<(&str, usize)> = None;
    for (name, len_opt) in lens {
        if let Some(len) = len_opt {
            if let Some((prev_name, prev_len)) = expected {
                if len != prev_len {
                    return Err(RolloutError::InvalidInput(format!(
                        "step {} {prev_name} len ({prev_len}) != {name} len ({len})",
                        step.step_index
                    )));
                }
            } else {
                expected = Some((name, len));
            }
        }
    }
    Ok(())
}

pub(crate) fn insert_step_tx(
    tx: &rusqlite::Transaction<'_>,
    run_id: &str,
    step: &StepInput,
    now: DateTime<Utc>,
    known_blocks: &mut HashSet<String>,
) -> Result<String> {
    validate_rl_tensors(step)?;
    validate_finite("step.cost_usd", step.cost_usd)?;
    let dur_i64 = u64_to_i64("step.duration_ms", step.duration_ms)?;

    let span_id = step
        .span_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("sp_{}", Uuid::new_v4().simple()));

    let merkle = plan_merkle_prefix(&step.input_messages, step.tools_schema.as_ref())?;
    {
        let mut exists_stmt =
            tx.prepare_cached("SELECT 1 FROM prefix_blocks WHERE block_hash = ?1")?;
        let mut inc_stmt = tx.prepare_cached(
            "UPDATE prefix_blocks SET ref_count = ref_count + 1 WHERE block_hash = ?1",
        )?;
        let mut ins_stmt = tx.prepare_cached(
            "INSERT INTO prefix_blocks (block_hash, role, raw_bytes, compressed_bytes, payload_zstd, ref_count, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 1, ?6)
             ON CONFLICT(block_hash) DO UPDATE SET ref_count = ref_count + 1",
        )?;

        for b in &merkle.pending_blocks {
            // Fast path: skip zstd compression if block already exists in DB or tx cache.
            let already_in_db = if known_blocks.contains(&b.block_hash) {
                true
            } else {
                let found = exists_stmt
                    .query_row(params![&b.block_hash], |_| Ok(()))
                    .optional()?
                    .is_some();
                if found {
                    known_blocks.insert(b.block_hash.clone());
                }
                found
            };

            if already_in_db {
                inc_stmt.execute(params![&b.block_hash])?;
            } else {
                let compressed = compress_bytes(&b.raw_bytes)?;
                ins_stmt.execute(params![
                    &b.block_hash,
                    &b.role,
                    u64_to_i64("raw_bytes", b.raw_bytes.len() as u64)?,
                    u64_to_i64("compressed_bytes", compressed.len() as u64)?,
                    &compressed,
                    now.to_rfc3339(),
                ])?;
                known_blocks.insert(b.block_hash.clone());
            }
        }
    }

    let block_hashes_json = serde_json::to_string(&merkle.block_hashes)?;
    let prefix_chain_json = serde_json::to_string(&merkle.prefix_chain)?;
    let tool_calls_json = serde_json::to_string(&step.tool_calls)?;
    let metadata_json = serde_json::to_string(&step.metadata)?;

    let token_ids_blob = match &step.token_ids {
        Some(v) => Some(encode_token_ids(v)?),
        None => None,
    };
    let logprobs_blob = match &step.logprobs {
        Some(v) => Some(encode_logprobs(v)?),
        None => None,
    };
    let loss_mask_blob = match &step.loss_mask {
        Some(v) => Some(encode_loss_mask(v)?),
        None => None,
    };

    let effective_input_text = step.input_text.clone().or_else(|| {
        step.input_messages
            .last()
            .map(|m| m.content.chars().take(4000).collect())
    });

    let mut step_stmt = tx.prepare_cached(
        "INSERT INTO steps (
            span_id, run_id, parent_span_id, step_index, kind, name, status,
            model, tool_name, prefix_hash, tools_schema_hash,
            block_hashes_json, prefix_chain_json, raw_message_bytes,
            input_text, output_text, tool_calls_json, error_message,
            input_tokens, output_tokens, cached_tokens, cost_usd, duration_ms,
            started_at, token_ids_blob, logprobs_blob, loss_mask_blob, metadata_json
        ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26,?27,?28)",
    )?;
    step_stmt.execute(params![
        &span_id,
        run_id,
        &step.parent_span_id,
        step.step_index as i64,
        step.kind.as_str(),
        &step.name,
        step.status.as_str(),
        &step.model,
        &step.tool_name,
        &merkle.cumulative_prefix_hash,
        &merkle.tools_schema_hash,
        &block_hashes_json,
        &prefix_chain_json,
        u64_to_i64("raw_message_bytes", merkle.total_raw_bytes as u64)?,
        &effective_input_text,
        &step.output_text,
        &tool_calls_json,
        &step.error_message,
        step.input_tokens as i64,
        step.output_tokens as i64,
        step.cached_tokens as i64,
        step.cost_usd,
        dur_i64,
        step.started_at.unwrap_or(now).to_rfc3339(),
        token_ids_blob,
        logprobs_blob,
        loss_mask_blob,
        &metadata_json,
    ])?;

    // Compute and store quantized 256-dim offline embedding for instant hybrid RRF retrieval
    let embed_text = format!(
        "{} {} {} {} {}",
        step.name,
        step.tool_name.as_deref().unwrap_or(""),
        effective_input_text.as_deref().unwrap_or(""),
        step.output_text.as_deref().unwrap_or(""),
        step.error_message.as_deref().unwrap_or("")
    );
    crate::search::upsert_step_embedding_tx(tx, &span_id, run_id, &embed_text)?;

    Ok(span_id)
}

pub(crate) fn load_steps_for_run(conn: &Connection, run_id: &str) -> Result<Vec<StepRecord>> {
    let mut stmt = conn.prepare(
        "SELECT
            span_id, run_id, parent_span_id, step_index, kind, name, status,
            model, tool_name, prefix_hash, tools_schema_hash, block_hashes_json,
            prefix_chain_json, input_text, output_text, tool_calls_json, error_message,
            input_tokens, output_tokens, cached_tokens, cost_usd, duration_ms,
            started_at, token_ids_blob, logprobs_blob, loss_mask_blob, metadata_json
         FROM steps
         WHERE run_id = ?1
         ORDER BY step_index ASC, rowid ASC",
    )?;

    let mut raw_rows = Vec::new();
    let mut all_hashes = Vec::new();

    let iter = stmt.query_map(params![run_id], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, Option<String>>(2)?,
            r.get::<_, i64>(3)?,
            r.get::<_, String>(4)?,
            r.get::<_, String>(5)?,
            r.get::<_, String>(6)?,
            r.get::<_, Option<String>>(7)?,
            r.get::<_, Option<String>>(8)?,
            r.get::<_, Option<String>>(9)?,
            r.get::<_, Option<String>>(10)?,
            r.get::<_, String>(11)?,
            r.get::<_, String>(12)?,
            r.get::<_, Option<String>>(13)?,
            r.get::<_, Option<String>>(14)?,
            r.get::<_, String>(15)?,
            r.get::<_, Option<String>>(16)?,
            r.get::<_, i64>(17)?,
            r.get::<_, i64>(18)?,
            r.get::<_, i64>(19)?,
            r.get::<_, f64>(20)?,
            r.get::<_, i64>(21)?,
            r.get::<_, String>(22)?,
            r.get::<_, Option<Vec<u8>>>(23)?,
            r.get::<_, Option<Vec<u8>>>(24)?,
            r.get::<_, Option<Vec<u8>>>(25)?,
            r.get::<_, String>(26)?,
        ))
    })?;

    for row in iter {
        let tup = row?;
        let hashes: Vec<String> = serde_json::from_str(&tup.11)?;
        let prefix_chain: Vec<String> = serde_json::from_str(&tup.12)?;
        all_hashes.extend(hashes.iter().cloned());
        if let Some(sh) = &tup.10 {
            all_hashes.push(sh.clone());
        }
        raw_rows.push((tup, hashes, prefix_chain));
    }

    let raw_block_map = load_raw_blocks_map(conn, &all_hashes)?;

    let mut steps = Vec::with_capacity(raw_rows.len());
    for (tup, hashes, prefix_chain) in raw_rows {
        let mut input_messages = Vec::with_capacity(hashes.len());
        for h in &hashes {
            let bytes = raw_block_map
                .get(h)
                .ok_or_else(|| RolloutError::NotFound(format!("missing prefix block {h}")))?;
            let msg: Message = serde_json::from_slice(bytes)?;
            input_messages.push(msg);
        }

        let tools_schema = match &tup.10 {
            Some(sh) => {
                let bytes = raw_block_map.get(sh).ok_or_else(|| {
                    RolloutError::NotFound(format!("missing tools_schema block {sh}"))
                })?;
                Some(serde_json::from_slice::<Value>(bytes)?)
            }
            None => None,
        };

        let tool_calls: Vec<ToolCall> = serde_json::from_str(&tup.15)?;
        let metadata: BTreeMap<String, Value> = serde_json::from_str(&tup.26)?;
        let started_at = DateTime::parse_from_rfc3339(&tup.22)
            .map(|d| d.with_timezone(&Utc))
            .map_err(|e| RolloutError::Codec(format!("invalid step timestamp '{}': {e}", tup.22)))?;
        let token_ids = match tup.23 {
            Some(b) => Some(decode_token_ids(&b)?),
            None => None,
        };
        let logprobs = match tup.24 {
            Some(b) => Some(decode_logprobs(&b)?),
            None => None,
        };
        let loss_mask = match tup.25 {
            Some(b) => Some(decode_loss_mask(&b)?),
            None => None,
        };

        steps.push(StepRecord {
            span_id: tup.0,
            run_id: tup.1,
            parent_span_id: tup.2,
            step_index: tup.3.max(0) as u32,
            kind: StepKind::from_str_lossy(&tup.4),
            name: tup.5,
            status: RunStatus::from_str_lossy(&tup.6),
            model: tup.7,
            tool_name: tup.8,
            prefix_hash: tup.9,
            tools_schema_hash: tup.10,
            tools_schema,
            block_hashes: hashes,
            prefix_chain,
            input_messages,
            input_text: tup.13,
            output_text: tup.14,
            tool_calls,
            error_message: tup.16,
            input_tokens: tup.17.max(0) as u32,
            output_tokens: tup.18.max(0) as u32,
            cached_tokens: tup.19.max(0) as u32,
            cost_usd: tup.20,
            duration_ms: tup.21.max(0) as u64,
            started_at,
            token_ids,
            logprobs,
            loss_mask,
            metadata,
        });
    }
    Ok(steps)
}

/// Chunked batch lookup of decompressed raw JSON payloads from `prefix_blocks`.
pub(crate) fn load_raw_blocks_map(
    conn: &Connection,
    hashes: &[String],
) -> Result<HashMap<String, Vec<u8>>> {
    let mut unique: Vec<&str> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for h in hashes {
        if seen.insert(h.as_str()) {
            unique.push(h.as_str());
        }
    }

    let mut map = HashMap::with_capacity(unique.len());
    // Query in chunks of 400 to stay well below SQLite's bind parameter limit (999)
    for chunk in unique.chunks(400) {
        let placeholders = std::iter::repeat_n("?", chunk.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT block_hash, raw_bytes, payload_zstd FROM prefix_blocks WHERE block_hash IN ({placeholders})"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(chunk.iter()), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        for row in rows {
            let (hash, raw_len_i64, blob) = row?;
            if raw_len_i64 < 0 || raw_len_i64 as u64 > MAX_BLOCK_RAW_BYTES as u64 {
                return Err(RolloutError::Codec(format!(
                    "corrupt prefix block {hash}: invalid raw_bytes {raw_len_i64}"
                )));
            }
            let raw = decompress_bytes(&blob, raw_len_i64 as usize)?;
            map.insert(hash, raw);
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    fn sample_step(idx: u32, messages: Vec<Message>) -> StepInput {
        StepInput {
            span_id: None,
            parent_span_id: None,
            step_index: idx,
            kind: StepKind::Llm,
            name: format!("llm_turn_{idx}"),
            status: RunStatus::Ok,
            model: Some("claude-sonnet-4".into()),
            tool_name: None,
            input_messages: messages,
            tools_schema: None,
            input_text: None,
            output_text: Some(format!("Action for turn {idx}")),
            tool_calls: vec![],
            error_message: None,
            input_tokens: 1000 + idx * 200,
            output_tokens: 150,
            cached_tokens: 800 + idx * 180,
            cost_usd: 0.01,
            duration_ms: 400,
            started_at: None,
            token_ids: Some(vec![101, 202, 303 + idx, 404]),
            logprobs: Some(vec![-0.1, -0.25, -0.5, -0.02]),
            loss_mask: Some(vec![false, false, true, true]),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn merkle_dedup_achieves_massive_compression_on_20_turn_agent() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("rollout.db");
        let store = RolloutStore::open(&db_path).unwrap();

        let sys = Message {
            role: "system".into(),
            content: "You are an autonomous SWE agent. Follow every repository invariant carefully. "
                .repeat(40),
            name: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let tools = json!([{"name": "bash", "description": "run shell"}]);

        let mut history = vec![sys];
        let mut steps = Vec::new();
        for turn in 0..20u32 {
            history.push(Message {
                role: if turn % 2 == 0 { "user" } else { "tool" }.into(),
                content: format!(
                    "Turn {turn} observation with logs and code context {}",
                    "x".repeat(200)
                ),
                name: None,
                tool_call_id: None,
                tool_calls: vec![],
            });
            let mut s = sample_step(turn, history.clone());
            s.tools_schema = Some(tools.clone());
            steps.push(s);
            history.push(Message {
                role: "assistant".into(),
                content: format!("Action for turn {turn}"),
                name: None,
                tool_call_id: None,
                tool_calls: vec![],
            });
        }

        let summary = store
            .ingest_run(IngestRunRequest {
                run_id: Some("run_20turn".into()),
                project: "swe-bench".into(),
                dataset: Some("eval_v1".into()),
                task_id: Some("task_42".into()),
                name: Some("fix_auth_bug".into()),
                model: Some("claude-sonnet-4".into()),
                status: Some(RunStatus::Ok),
                reward: Some(1.0),
                parent_run_id: None,
                fork_step: None,
                tags: BTreeMap::new(),
                metadata: BTreeMap::new(),
                started_at: None,
                steps,
            })
            .unwrap();

        assert_eq!(summary.step_count, 20);
        let stats = store.storage_stats().unwrap();
        assert!(
            stats.dedup_ratio > 6.0,
            "expected >6x prefix dedup ratio, got {:.2}x",
            stats.dedup_ratio
        );
        assert!(
            stats.total_compression_ratio > 15.0,
            "expected >15x total compression ratio, got {:.2}x",
            stats.total_compression_ratio
        );

        drop(store);
        let reopened = RolloutStore::open(&db_path).unwrap();
        let detail = reopened.get_run_detail("run_20turn").unwrap();
        assert_eq!(detail.steps.len(), 20);
        assert_eq!(detail.steps[19].input_messages.len(), 40);
        assert_eq!(detail.steps[19].prefix_chain.len(), 40);
        assert_eq!(detail.steps[19].tools_schema, Some(tools));
        assert_eq!(detail.steps[19].token_ids, Some(vec![101, 202, 322, 404]));
        assert_eq!(detail.steps[19].loss_mask, Some(vec![false, false, true, true]));

        assert!(reopened.delete_run("run_20turn").unwrap());
        let after = reopened.storage_stats().unwrap();
        assert_eq!(after.total_runs, 0);
        assert_eq!(after.unique_prefix_blocks, 0);
    }

    #[test]
    fn shared_prefix_blocks_survive_delete_and_replace() {
        let store = RolloutStore::open_in_memory().unwrap();
        let shared_sys = Message {
            role: "system".into(),
            content: "Shared system prompt across runs".into(),
            name: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let tools = json!([{"name": "grep"}]);

        let make_run = |id: &str, user_msg: &str| IngestRunRequest {
            run_id: Some(id.into()),
            project: "p".into(),
            dataset: None,
            task_id: None,
            name: Some(id.into()),
            model: Some("gpt-4o".into()),
            status: Some(RunStatus::Ok),
            reward: None,
            parent_run_id: None,
            fork_step: None,
            tags: BTreeMap::new(),
            metadata: BTreeMap::new(),
            started_at: None,
            steps: vec![{
                let mut s = sample_step(
                    0,
                    vec![
                        shared_sys.clone(),
                        Message {
                            role: "user".into(),
                            content: user_msg.into(),
                            name: None,
                            tool_call_id: None,
                            tool_calls: vec![],
                        },
                    ],
                );
                s.tools_schema = Some(tools.clone());
                s
            }],
        };

        store
            .ingest_runs_batch(vec![make_run("run_a", "hello a"), make_run("run_b", "hello b")])
            .unwrap();
        // 1 shared sys + 1 shared tools_schema + 2 unique user msgs = 4 unique blocks
        assert_eq!(store.storage_stats().unwrap().unique_prefix_blocks, 4);

        // Replace run_a with different user msg -> run_b's shared blocks must remain intact
        store.ingest_run(make_run("run_a", "hello a v2")).unwrap();
        assert_eq!(store.storage_stats().unwrap().unique_prefix_blocks, 4);
        assert_eq!(store.get_run_detail("run_b").unwrap().steps[0].input_messages[0], shared_sys);

        // Delete run_a -> run_b still loads cleanly (3 unique blocks remain)
        assert!(store.delete_run("run_a").unwrap());
        assert_eq!(store.storage_stats().unwrap().unique_prefix_blocks, 3);
        let b = store.get_run_detail("run_b").unwrap();
        assert_eq!(b.steps[0].tools_schema, Some(tools));

        // Delete run_b -> all prefix blocks reach ref_count 0 and are cleaned up
        assert!(store.delete_run("run_b").unwrap());
        assert_eq!(store.storage_stats().unwrap().unique_prefix_blocks, 0);
    }

    #[test]
    fn append_step_evals_fts_filters_and_validation() {
        let store = RolloutStore::open_in_memory().unwrap();

        // Empty run_id rejected
        assert!(store.append_step("   ", "p", sample_step(0, vec![])).is_err());

        // RL tensor mismatch rejected even when token_ids is None
        let mut bad_rl = sample_step(0, vec![]);
        bad_rl.token_ids = None;
        bad_rl.logprobs = Some(vec![-0.1, -0.2]);
        bad_rl.loss_mask = Some(vec![true]);
        assert!(store.append_step("run_bad", "p", bad_rl).is_err());

        // NaN cost rejected
        let mut bad_nan = sample_step(0, vec![]);
        bad_nan.cost_usd = f64::NAN;
        assert!(store.append_step("run_bad", "p", bad_nan).is_err());

        // Append step creates run and updates cleanly
        let mut s0 = sample_step(0, vec![]);
        s0.span_id = Some("sp_unique".into());
        s0.tool_name = Some("pytest".into());
        s0.input_text = Some("running auth_bug 100% check".into());
        s0.output_text = Some("ConnectionRefusedError on port 5432".into());
        s0.status = RunStatus::Error;
        s0.error_message = Some("ConnectionRefusedError".into());
        store.append_step("run_live", "swe", s0).unwrap();

        // Duplicate span_id rolls back cleanly without corrupting run aggregates
        let mut dup = sample_step(1, vec![]);
        dup.span_id = Some("sp_unique".into());
        assert!(store.append_step("run_live", "swe", dup).is_err());
        assert_eq!(store.get_run_detail("run_live").unwrap().run.step_count, 1);

        // Append recovery step -> run status recovers to OK
        let mut s1 = sample_step(1, vec![]);
        s1.status = RunStatus::Ok;
        s1.output_text = Some("All 42 pytest assertions passed".into());
        store.append_step("run_live", "swe", s1).unwrap();
        let detail = store.get_run_detail("run_live").unwrap();
        assert_eq!(detail.run.step_count, 2);
        assert_eq!(detail.run.error_count, 1);
        assert_eq!(detail.run.status, RunStatus::Ok);

        // Evals + NotFound + reward update
        assert!(store.add_eval("no_such_run", "pass", 1.0, true, None).is_err());
        store
            .add_eval("run_live", "unit_tests", 1.0, true, Some("all green".into()))
            .unwrap();
        assert!(store.update_run_reward("run_live", Some(0.95)).unwrap());

        // Wildcard LIKE escaping: literal "100%" matches, literal "authXbug" must NOT match "auth_bug"
        let hit_pct = store
            .list_runs(&RunFilter {
                search: Some("100%".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(hit_pct.len(), 1);

        let no_wild = store
            .list_runs(&RunFilter {
                search: Some("auth_bug".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(no_wild.len(), 1);
        let not_matched = store
            .list_runs(&RunFilter {
                search: Some("authXbug".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(not_matched.len(), 0);

        // FTS5 BM25 search finds the step, and deleting the run removes FTS5 entries
        let fts_hits = store.search_steps_fts("ConnectionRefusedError", 10).unwrap();
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].run_id, "run_live");

        assert!(store.delete_run("run_live").unwrap());
        assert!(store.search_steps_fts("ConnectionRefusedError", 10).unwrap().is_empty());
        assert_eq!(store.storage_stats().unwrap().total_evals, 0);
    }

    #[test]
    fn missing_prefix_block_returns_error_not_silent_truncation() {
        let store = RolloutStore::open_in_memory().unwrap();
        let m = Message {
            role: "user".into(),
            content: "important context".into(),
            name: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        store
            .ingest_run(IngestRunRequest {
                run_id: Some("run_corrupt".into()),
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
                steps: vec![sample_step(0, vec![m])],
            })
            .unwrap();

        // Simulate missing prefix block corruption
        store.conn.lock().execute("DELETE FROM prefix_blocks", []).unwrap();
        assert!(store.get_run_detail("run_corrupt").is_err());
    }

    #[test]
    fn multi_connection_wal_concurrent_writes_succeed() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("wal_concurrent.db");
        let _init = RolloutStore::open(&db_path).unwrap();

        let mut handles = Vec::new();
        for worker in 0..4usize {
            let p = db_path.clone();
            handles.push(std::thread::spawn(move || {
                let store = RolloutStore::open(&p).unwrap();
                for i in 0..10u32 {
                    let msg = Message {
                        role: "user".into(),
                        content: format!("worker {worker} iter {i}"),
                        name: None,
                        tool_call_id: None,
                        tool_calls: vec![],
                    };
                    store
                        .ingest_run(IngestRunRequest {
                            run_id: Some(format!("run_w{worker}_{i}")),
                            project: "wal".into(),
                            dataset: None,
                            task_id: None,
                            name: None,
                            model: Some("gpt-4o".into()),
                            status: Some(RunStatus::Ok),
                            reward: Some(1.0),
                            parent_run_id: None,
                            fork_step: None,
                            tags: BTreeMap::new(),
                            metadata: BTreeMap::new(),
                            started_at: None,
                            steps: vec![sample_step(0, vec![msg])],
                        })
                        .unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let store = RolloutStore::open(&db_path).unwrap();
        assert_eq!(store.storage_stats().unwrap().total_runs, 40);
    }
}
