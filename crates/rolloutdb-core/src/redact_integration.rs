//! Atomic integration of `rolloutdb-redact` into `RolloutStore` ingest, step append, evals & audit.
//!
//! Guarantees:
//! - Data insert + `redaction_events` insert execute in the EXACT SAME `IMMEDIATE` transaction.
//! - Missing `step.span_id` is generated BEFORE scrubbing so `redaction_events.span_id` always
//!   matches `steps.span_id`.
//! - Scrubs ALL persisted text/JSON fields (messages, `tools_schema`, tool calls, input/output/error,
//!   step/tool/run names, project/dataset/task_id, tags/metadata keys & values, evals).
//! - Clears RL tensors (`token_ids`/`logprobs`/`loss_mask`) on redacted steps so raw secret token IDs
//!   never touch disk or GRPO/RLPack exports.
//! - Rejects untrusted `run_id` / `span_id` / `parent_span_id` containing secrets/PII in `Redact` mode.
//! - Persists ephemeral BLAKE3-keyed per-`run_id` placeholder state so multi-turn proxy & `append_step`
//!   calls maintain 100% consistent `<SECRET:..._1>` / `<PII:..._1>` placeholders across turns!

use crate::error::{Result, RolloutError};
use crate::models::{
    EvalRecord, IngestRunRequest, RedactionAuditSummary, RedactionEventRecord, RunSummary,
    StepInput,
};
use crate::store::{
    append_step_in_tx, ingest_run_tx, parse_dt_rusqlite, u64_to_i64, validate_finite, RolloutStore,
};
use chrono::Utc;
use rolloutdb_redact::{RedactMode, RedactionFinding, RunPlaceholderState, RunRedactor};
use rusqlite::{params, TransactionBehavior};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use uuid::Uuid;

const MAX_CACHED_RUN_STATES: usize = 1024;

fn ensure_span_id(step: &mut StepInput) -> String {
    let sid = step
        .span_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("sp_{}", Uuid::new_v4().simple()));
    step.span_id = Some(sid.clone());
    sid
}

fn check_identifier_safe(field: &str, val: &str, mode: RedactMode) -> Result<()> {
    if mode == RedactMode::Redact && RunRedactor::contains_finding(val) {
        return Err(RolloutError::InvalidInput(format!(
            "{field} contains a detected secret or PII while redaction is enforced"
        )));
    }
    Ok(())
}

fn scrub_string_map(redactor: &mut RunRedactor, map: &mut BTreeMap<String, String>) {
    let do_mutate = redactor.mode() == RedactMode::Redact;
    let old = std::mem::take(map);
    for (k, v) in old {
        let new_v = redactor.process_kv(&k, &v);
        let new_k = redactor.process_str(&k);
        if do_mutate {
            map.insert(new_k, new_v);
        } else {
            map.insert(k, v);
        }
    }
}

fn scrub_json_map(redactor: &mut RunRedactor, map: &mut BTreeMap<String, serde_json::Value>) {
    let do_mutate = redactor.mode() == RedactMode::Redact;
    let old = std::mem::take(map);
    for (k, mut v) in old {
        if let serde_json::Value::String(s) = &mut v {
            let next = redactor.process_kv(&k, s);
            if do_mutate {
                *s = next;
            }
        } else {
            redactor.process_json(&mut v);
        }
        let new_k = redactor.process_str(&k);
        if do_mutate {
            map.insert(new_k, v);
        } else {
            map.insert(k, v);
        }
    }
}

fn scrub_step_with(redactor: &mut RunRedactor, step: &mut StepInput) -> Result<Vec<RedactionFinding>> {
    if redactor.mode() == RedactMode::Off {
        return Ok(Vec::new());
    }
    if let Some(sid) = &step.span_id {
        check_identifier_safe("step.span_id", sid, redactor.mode())?;
    }
    if let Some(psid) = &step.parent_span_id {
        check_identifier_safe("step.parent_span_id", psid, redactor.mode())?;
    }

    let do_mutate = redactor.mode() == RedactMode::Redact;

    // 1. Scrub content fields that correspond to RL token_ids first to know whether tensors must be cleared
    for msg in &mut step.input_messages {
        let next = redactor.process_str(&msg.content);
        if do_mutate {
            msg.content = next;
        }
        if let Some(n) = &mut msg.name {
            let nn = redactor.process_str(n);
            if do_mutate {
                *n = nn;
            }
        }
        if let Some(tcid) = &mut msg.tool_call_id {
            let nt = redactor.process_str(tcid);
            if do_mutate {
                *tcid = nt;
            }
        }
        for tc in &mut msg.tool_calls {
            let nid = redactor.process_str(&tc.id);
            let nname = redactor.process_str(&tc.name);
            if do_mutate {
                tc.id = nid;
                tc.name = nname;
            }
            redactor.process_json(&mut tc.arguments);
        }
    }
    if let Some(txt) = &mut step.input_text {
        let next = redactor.process_str(txt);
        if do_mutate {
            *txt = next;
        }
    }
    if let Some(txt) = &mut step.output_text {
        let next = redactor.process_str(txt);
        if do_mutate {
            *txt = next;
        }
    }
    for tc in &mut step.tool_calls {
        let nid = redactor.process_str(&tc.id);
        let nname = redactor.process_str(&tc.name);
        if do_mutate {
            tc.id = nid;
            tc.name = nname;
        }
        redactor.process_json(&mut tc.arguments);
    }

    let content_had_findings = !redactor.findings().is_empty();
    if do_mutate && content_had_findings && (step.token_ids.is_some() || step.logprobs.is_some() || step.loss_mask.is_some()) {
        // Prevent raw secret tokens from leaking via exact token_ids or GRPO/RLPack exports!
        step.token_ids = None;
        step.logprobs = None;
        step.loss_mask = None;
        step.metadata
            .insert("redacted_rl_tensors".into(), json!(true));
    }

    // 2. Scrub remaining step fields including tools_schema, name, tool_name, error_message, metadata
    if let Some(schema) = &mut step.tools_schema {
        redactor.process_json(schema);
    }
    let next_name = redactor.process_str(&step.name);
    if do_mutate {
        step.name = next_name;
    }
    if let Some(tn) = &mut step.tool_name {
        let next_tn = redactor.process_str(tn);
        if do_mutate {
            *tn = next_tn;
        }
    }
    if let Some(err) = &mut step.error_message {
        let next_err = redactor.process_str(err);
        if do_mutate {
            *err = next_err;
        }
    }
    scrub_json_map(redactor, &mut step.metadata);

    Ok(redactor.take_step_findings())
}

fn scrub_ingest_request_inner(
    req: &mut IngestRunRequest,
    mode: RedactMode,
) -> Result<(RunPlaceholderState, Vec<(Option<String>, Vec<RedactionFinding>)>)> {
    if mode == RedactMode::Off {
        return Ok((RunPlaceholderState::default(), Vec::new()));
    }
    if let Some(rid) = &req.run_id {
        check_identifier_safe("run_id", rid, mode)?;
    }

    let mut redactor = RunRedactor::new(mode);
    let do_mutate = mode == RedactMode::Redact;
    let mut all = Vec::new();

    let next_proj = redactor.process_str(&req.project);
    if do_mutate {
        req.project = next_proj;
    }
    if let Some(ds) = &mut req.dataset {
        let next = redactor.process_str(ds);
        if do_mutate {
            *ds = next;
        }
    }
    if let Some(tid) = &mut req.task_id {
        let next = redactor.process_str(tid);
        if do_mutate {
            *tid = next;
        }
    }
    if let Some(name) = &mut req.name {
        let next = redactor.process_str(name);
        if do_mutate {
            *name = next;
        }
    }
    scrub_string_map(&mut redactor, &mut req.tags);
    scrub_json_map(&mut redactor, &mut req.metadata);
    let run_level = redactor.take_step_findings();
    if !run_level.is_empty() {
        all.push((None, run_level));
    }

    for step in &mut req.steps {
        let sid = ensure_span_id(step);
        let step_findings = scrub_step_with(&mut redactor, step)?;
        if !step_findings.is_empty() {
            all.push((Some(sid), step_findings));
        }
    }
    Ok((redactor.into_state(), all))
}

fn record_redaction_findings_tx(
    tx: &rusqlite::Transaction<'_>,
    run_id: &str,
    span_id: Option<&str>,
    mode: RedactMode,
    findings: &[RedactionFinding],
) -> Result<()> {
    if findings.is_empty() || mode == RedactMode::Off {
        return Ok(());
    }
    let now = Utc::now().to_rfc3339();
    let mut stmt = tx.prepare_cached(
        "INSERT INTO redaction_events (event_id, run_id, span_id, rule_name, category, mode, match_count, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
    )?;
    for f in findings {
        let eid = format!("red_{}", Uuid::new_v4().simple());
        stmt.execute(params![
            &eid,
            run_id,
            span_id,
            &f.rule_name,
            f.category.as_str(),
            mode.as_str(),
            f.count as i64,
            &now
        ])?;
    }
    Ok(())
}

impl RolloutStore {
    fn save_run_placeholder_state(&self, run_id: &str, state: RunPlaceholderState) {
        let mut guard = self.redact_states.lock();
        if guard.len() >= MAX_CACHED_RUN_STATES && !guard.contains_key(run_id) {
            if let Some(evict_key) = guard.keys().next().cloned() {
                guard.remove(&evict_key);
            }
        }
        guard.insert(run_id.to_string(), state);
    }

    fn take_run_placeholder_state(&self, run_id: &str) -> RunPlaceholderState {
        self.redact_states
            .lock()
            .get(run_id)
            .cloned()
            .unwrap_or_default()
    }

    /// Atomically ingest a run AND record all redaction audit findings inside ONE `IMMEDIATE` transaction.
    pub fn ingest_run_with_redact(
        &self,
        mut req: IngestRunRequest,
        mode: RedactMode,
    ) -> Result<RunSummary> {
        let (ph_state, findings) = scrub_ingest_request_inner(&mut req, mode)?;
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut known_blocks = HashSet::new();
        let summary = ingest_run_tx(&tx, req, &mut known_blocks)?;
        for (span_id, list) in &findings {
            record_redaction_findings_tx(&tx, &summary.run_id, span_id.as_deref(), mode, list)?;
        }
        tx.commit()?;
        drop(conn);

        if mode != RedactMode::Off {
            self.save_run_placeholder_state(&summary.run_id, ph_state);
        }
        Ok(summary)
    }

    /// Atomically ingest a batch of runs + all their redaction audit findings in ONE `IMMEDIATE` transaction.
    pub fn ingest_runs_batch_with_redact(
        &self,
        mut reqs: Vec<IngestRunRequest>,
        mode: RedactMode,
    ) -> Result<Vec<RunSummary>> {
        let mut prepared = Vec::with_capacity(reqs.len());
        for req in &mut reqs {
            prepared.push(scrub_ingest_request_inner(req, mode)?);
        }

        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut known_blocks = HashSet::new();
        let mut summaries = Vec::with_capacity(reqs.len());
        let mut states_to_save = Vec::new();

        for (req, (ph_state, findings)) in reqs.into_iter().zip(prepared.into_iter()) {
            let summary = ingest_run_tx(&tx, req, &mut known_blocks)?;
            for (span_id, list) in &findings {
                record_redaction_findings_tx(&tx, &summary.run_id, span_id.as_deref(), mode, list)?;
            }
            if mode != RedactMode::Off {
                states_to_save.push((summary.run_id.clone(), ph_state));
            }
            summaries.push(summary);
        }
        tx.commit()?;
        drop(conn);

        for (rid, st) in states_to_save {
            self.save_run_placeholder_state(&rid, st);
        }
        Ok(summaries)
    }

    /// Atomically append a step + record redaction audit findings inside ONE `IMMEDIATE` transaction,
    /// maintaining consistent per-`run_id` placeholder numbering across multi-turn proxy/SDK calls!
    /// Returns `(span_id, scrubbed_step_name)`.
    pub fn append_step_with_redact(
        &self,
        run_id: &str,
        project: &str,
        mut step: StepInput,
        mode: RedactMode,
        auto_index: bool,
    ) -> Result<(String, String)> {
        let run_id_trimmed = run_id.trim();
        if run_id_trimmed.is_empty() {
            return Err(RolloutError::InvalidInput("run_id cannot be empty".into()));
        }
        check_identifier_safe("run_id", run_id_trimmed, mode)?;

        let prev_state = if mode != RedactMode::Off {
            self.take_run_placeholder_state(run_id_trimmed)
        } else {
            RunPlaceholderState::default()
        };
        let mut redactor = RunRedactor::with_state(mode, prev_state);
        let eff_project = if project.trim().is_empty() {
            "default".to_string()
        } else {
            let p = redactor.process_str(project.trim());
            if mode == RedactMode::Redact {
                p
            } else {
                project.trim().to_string()
            }
        };
        let mut findings = redactor.take_step_findings();
        let sid = ensure_span_id(&mut step);
        findings.extend(scrub_step_with(&mut redactor, &mut step)?);
        let next_state = redactor.into_state();

        validate_finite("step.cost_usd", step.cost_usd)?;
        let step_dur_i64 = u64_to_i64("step.duration_ms", step.duration_ms)?;

        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if auto_index {
            let next_idx: i64 = tx.query_row(
                "SELECT COALESCE(MAX(step_index) + 1, 0) FROM steps WHERE run_id = ?1",
                params![run_id_trimmed],
                |r| r.get(0),
            )?;
            step.step_index = u32::try_from(next_idx.max(0))
                .map_err(|_| RolloutError::InvalidInput("step_index overflow".into()))?;
        }
        let span_id = append_step_in_tx(&tx, run_id_trimmed, &eff_project, &step, step_dur_i64)?;
        record_redaction_findings_tx(&tx, run_id_trimmed, Some(&span_id), mode, &findings)?;
        tx.commit()?;
        drop(conn);

        if mode != RedactMode::Off {
            self.save_run_placeholder_state(run_id_trimmed, next_state);
        }
        debug_assert_eq!(span_id, sid);
        Ok((span_id, step.name))
    }

    /// Atomically add an evaluation record with secret/PII scrubbing & audit logging.
    pub fn add_eval_with_redact(
        &self,
        run_id: &str,
        name: &str,
        score: f64,
        passed: bool,
        reason: Option<String>,
        mode: RedactMode,
    ) -> Result<EvalRecord> {
        validate_finite("eval.score", score)?;
        let prev_state = if mode != RedactMode::Off {
            self.take_run_placeholder_state(run_id)
        } else {
            RunPlaceholderState::default()
        };
        let mut redactor = RunRedactor::with_state(mode, prev_state);
        let do_mutate = mode == RedactMode::Redact;

        let scrubbed_name = {
            let n = redactor.process_str(name);
            if do_mutate { n } else { name.to_string() }
        };
        let scrubbed_reason = reason.map(|r| {
            let next = redactor.process_str(&r);
            if do_mutate { next } else { r }
        });
        let findings = redactor.take_step_findings();
        let next_state = redactor.into_state();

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
                &scrubbed_name,
                score,
                if passed { 1 } else { 0 },
                &scrubbed_reason,
                now.to_rfc3339()
            ],
        )?;
        record_redaction_findings_tx(&tx, run_id, None, mode, &findings)?;
        tx.commit()?;
        drop(conn);

        if mode != RedactMode::Off {
            self.save_run_placeholder_state(run_id, next_state);
        }

        Ok(EvalRecord {
            eval_id,
            run_id: run_id.to_string(),
            name: scrubbed_name,
            score,
            passed,
            reason: scrubbed_reason,
            created_at: now,
        })
    }

    /// SQL-aggregated redaction audit summary (O(1) memory for totals + bounded `LIMIT` for recent events).
    pub fn redaction_audit(
        &self,
        run_id: Option<&str>,
        limit: u32,
    ) -> Result<RedactionAuditSummary> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let cap = limit.clamp(1, 500) as i64;

        let (total_events, total_matches, affected_runs): (i64, i64, i64) = if let Some(rid) = run_id {
            tx.query_row(
                "SELECT COUNT(*), COALESCE(SUM(match_count), 0), COUNT(DISTINCT run_id)
                 FROM redaction_events WHERE run_id = ?1",
                params![rid],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?
        } else {
            tx.query_row(
                "SELECT COUNT(*), COALESCE(SUM(match_count), 0), COUNT(DISTINCT run_id)
                 FROM redaction_events",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?
        };

        let mut by_rule = BTreeMap::new();
        {
            let mut stmt = if run_id.is_some() {
                tx.prepare(
                    "SELECT rule_name, COALESCE(SUM(match_count), 0)
                     FROM redaction_events WHERE run_id = ?1 GROUP BY rule_name",
                )?
            } else {
                tx.prepare(
                    "SELECT rule_name, COALESCE(SUM(match_count), 0)
                     FROM redaction_events GROUP BY rule_name",
                )?
            };
            let rows = if let Some(rid) = run_id {
                stmt.query_map(params![rid], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as u64))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                stmt.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as u64))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            };
            for (k, v) in rows {
                by_rule.insert(k, v);
            }
        }

        let mut by_category = BTreeMap::new();
        {
            let mut stmt = if run_id.is_some() {
                tx.prepare(
                    "SELECT category, COALESCE(SUM(match_count), 0)
                     FROM redaction_events WHERE run_id = ?1 GROUP BY category",
                )?
            } else {
                tx.prepare(
                    "SELECT category, COALESCE(SUM(match_count), 0)
                     FROM redaction_events GROUP BY category",
                )?
            };
            let rows = if let Some(rid) = run_id {
                stmt.query_map(params![rid], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as u64))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                stmt.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as u64))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?
            };
            for (k, v) in rows {
                by_category.insert(k, v);
            }
        }

        let recent_events: Vec<RedactionEventRecord> = {
            let mut stmt = if run_id.is_some() {
                tx.prepare(
                    "SELECT event_id, run_id, span_id, rule_name, category, mode, match_count, created_at
                     FROM redaction_events WHERE run_id = ?1
                     ORDER BY created_at DESC LIMIT ?2",
                )?
            } else {
                tx.prepare(
                    "SELECT event_id, run_id, span_id, rule_name, category, mode, match_count, created_at
                     FROM redaction_events
                     ORDER BY created_at DESC LIMIT ?1",
                )?
            };
            let mapper = |r: &rusqlite::Row<'_>| -> rusqlite::Result<RedactionEventRecord> {
                let ts: String = r.get(7)?;
                let created_at = parse_dt_rusqlite(&ts, 7)?;
                Ok(RedactionEventRecord {
                    event_id: r.get(0)?,
                    run_id: r.get(1)?,
                    span_id: r.get(2)?,
                    rule_name: r.get(3)?,
                    category: r.get(4)?,
                    mode: r.get(5)?,
                    match_count: r.get::<_, i64>(6)?.max(0) as u64,
                    created_at,
                })
            };
            if let Some(rid) = run_id {
                stmt.query_map(params![rid, cap], mapper)?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            } else {
                stmt.query_map(params![cap], mapper)?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            }
        };

        Ok(RedactionAuditSummary {
            total_events: total_events.max(0) as u64,
            total_matches: total_matches.max(0) as u64,
            affected_runs: affected_runs.max(0) as u64,
            by_rule,
            by_category,
            recent_events,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Message, RunStatus, StepKind};
    use serde_json::json;

    #[test]
    fn atomic_redact_scrubs_tools_schema_clears_rl_tensors_sets_span_id_and_tracks_multi_turn() {
        let store = RolloutStore::open_in_memory().unwrap();
        let fake_aws = "AKIAIOSFODNN7EXAMPLE";
        let fake_email = "founder@rolloutdb.dev";

        // 1. Ingest with span_id: None, secret inside tools_schema & input_messages, plus token_ids
        store
            .ingest_run_with_redact(
                IngestRunRequest {
                    run_id: Some("run_sec_1".into()),
                    project: "sec".into(),
                    dataset: None,
                    task_id: None,
                    name: Some("deploy_job".into()),
                    model: Some("gpt-4o".into()),
                    status: Some(RunStatus::Ok),
                    reward: None,
                    parent_run_id: None,
                    fork_step: None,
                    tags: BTreeMap::new(),
                    metadata: BTreeMap::new(),
                    started_at: None,
                    steps: vec![StepInput {
                        span_id: None, // must be generated BEFORE redaction so audit span_id is non-null!
                        parent_span_id: None,
                        step_index: 0,
                        kind: StepKind::Llm,
                        name: "llm".into(),
                        status: RunStatus::Ok,
                        model: Some("gpt-4o".into()),
                        tool_name: None,
                        input_messages: vec![Message {
                            role: "user".into(),
                            content: format!("Deploy with {fake_aws} and notify {fake_email}"),
                            name: None,
                            tool_call_id: None,
                            tool_calls: vec![],
                        }],
                        tools_schema: Some(json!([{"name": "s3", "password": "SuperSecretPassword123456"}])),
                        input_text: None,
                        output_text: Some(format!("Done notifying {fake_email}")),
                        tool_calls: vec![],
                        error_message: None,
                        input_tokens: 50,
                        output_tokens: 10,
                        cached_tokens: 0,
                        cost_usd: 0.0,
                        duration_ms: 20,
                        started_at: None,
                        token_ids: Some(vec![10, 20, 30]),
                        logprobs: Some(vec![-0.1, -0.2, -0.3]),
                        loss_mask: Some(vec![true, true, true]),
                        metadata: BTreeMap::new(),
                    }],
                },
                RedactMode::Redact,
            )
            .unwrap();

        let detail = store.get_run_detail("run_sec_1").unwrap();
        let st0 = &detail.steps[0];
        assert!(!st0.input_messages[0].content.contains(fake_aws));
        assert!(!st0.tools_schema.as_ref().unwrap().to_string().contains("SuperSecretPassword123456"));
        // Exact token_ids cleared so raw secret tokens never persist or export!
        assert!(st0.token_ids.is_none());
        assert_eq!(st0.metadata.get("redacted_rl_tensors"), Some(&json!(true)));

        let audit = store.redaction_audit(Some("run_sec_1"), 50).unwrap();
        assert!(audit.recent_events.iter().all(|e| e.span_id.as_deref() == Some(&st0.span_id)));

        // 2. Multi-turn append_step_with_redact preserves consistent placeholder IDs across turns!
        let second_email = "second@rolloutdb.dev";
        store
            .append_step_with_redact(
                "run_sec_1",
                "sec",
                StepInput {
                    span_id: None,
                    parent_span_id: None,
                    step_index: 0,
                    kind: StepKind::Tool,
                    name: "notify".into(),
                    status: RunStatus::Ok,
                    model: None,
                    tool_name: Some("notify".into()),
                    input_messages: vec![],
                    tools_schema: None,
                    input_text: None,
                    output_text: Some(format!("Sent to {fake_email} and {second_email}")),
                    tool_calls: vec![],
                    error_message: None,
                    input_tokens: 0,
                    output_tokens: 0,
                    cached_tokens: 0,
                    cost_usd: 0.0,
                    duration_ms: 5,
                    started_at: None,
                    token_ids: None,
                    logprobs: None,
                    loss_mask: None,
                    metadata: BTreeMap::new(),
                },
                RedactMode::Redact,
                true,
            )
            .unwrap();
        let d2 = store.get_run_detail("run_sec_1").unwrap();
        let out2 = d2.steps[1].output_text.as_deref().unwrap();
        assert!(out2.contains("<PII:EMAIL_1>"), "expected EMAIL_1 consistency, got: {out2}");
        assert!(out2.contains("<PII:EMAIL_2>"), "expected EMAIL_2, got: {out2}");

        // 3. Untrusted run_id containing a secret rejected in Redact mode!
        assert!(store
            .append_step_with_redact(
                fake_aws,
                "sec",
                StepInput {
                    span_id: None,
                    parent_span_id: None,
                    step_index: 0,
                    kind: StepKind::Tool,
                    name: "t".into(),
                    status: RunStatus::Ok,
                    model: None,
                    tool_name: None,
                    input_messages: vec![],
                    tools_schema: None,
                    input_text: None,
                    output_text: None,
                    tool_calls: vec![],
                    error_message: None,
                    input_tokens: 0,
                    output_tokens: 0,
                    cached_tokens: 0,
                    cost_usd: 0.0,
                    duration_ms: 1,
                    started_at: None,
                    token_ids: None,
                    logprobs: None,
                    loss_mask: None,
                    metadata: BTreeMap::new(),
                },
                RedactMode::Redact,
                true,
            )
            .is_err());

        // 4. Eval redaction scrubs secrets in eval reason!
        let ev = store
            .add_eval_with_redact(
                "run_sec_1",
                "leak_check",
                0.0,
                false,
                Some(format!("Found {fake_aws} in output")),
                RedactMode::Redact,
            )
            .unwrap();
        assert!(!ev.reason.as_deref().unwrap().contains(fake_aws));
        assert!(ev.reason.as_deref().unwrap().contains("<SECRET:AWS_ACCESS_KEY_1>"));
    }
}
