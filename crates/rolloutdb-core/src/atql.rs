//! Safe SQL + ATQL (Agent Trajectory Query Language) engine.
//!
//! Security guarantees on SQL queries:
//! - Only `SELECT`, `WITH`, or `EXPLAIN` single-statement queries are accepted.
//! - Rejects DML/DDL keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `ATTACH`, `PRAGMA`)
//!   and properly tokenizes `'...'`, `"..."`, `[...]`, `` `...` ``, `--`, and `/* */`.
//! - Enforces SQLite authorizer callback permitting ONLY `Select`, `Read` (blocking `pragma_*`
//!   virtual tables like `pragma_database_list`!), and safe `Function`s.
//! - Caps `SQLITE_LIMIT_LENGTH` (8 MiB), `SQLITE_LIMIT_EXPR_DEPTH` (100), and
//!   `SQLITE_LIMIT_COMPOUND_SELECT` (20) to block single-opcode OOM bombs like `zeroblob(500000000)`.
//! - File-backed stores run read-only SQL on a dedicated `SQLITE_OPEN_READ_ONLY` connection so
//!   analytical queries never stall concurrent WAL writers.
//! - Supports `WHERE ... TRAJECTORY '<pattern>'` inside standard SQL queries!
//!
//! Supported ATQL commands:
//! - Standard read-only SQL (`SELECT ...`, `WITH ...`, `EXPLAIN ...`, including `TRAJECTORY '<pat>'`)
//! - `SEQ_MATCH '<pattern>' [LIMIT n]`
//! - `SHOW TREE '<run_id>'`
//! - `ANALYZE CACHE '<run_id>'`
//! - `DIFF TRAJECTORIES '<run_a>' VS '<run_b>'`
//! - `DIVERGE '<pass_id>' VS '<fail_id>'`
//! - `TOP ERRORS [DATASET '<ds>'] [TASK '<tid>'] [LIMIT n]`
//! - `FORK '<run_id>' AT STEP <k>`
//! - `MINE DPO PAIRS [DATASET '<ds>'] [MIN_MARGIN <f>] [LIMIT n]`

use crate::error::{Result, RolloutError};
use crate::store::RolloutStore;
use regex::Regex;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::limits::Limit;
use rusqlite::{types::ValueRef, Connection};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub const DEFAULT_MAX_ROWS: usize = 500;
pub const HARD_MAX_ROWS: usize = 5000;
pub const SQL_TIMEOUT_MS: u64 = 5000;
const SQL_MAX_VALUE_BYTES: i32 = 8 * 1024 * 1024; // 8 MiB anti-zeroblob cap

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResult {
    pub kind: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub row_count: usize,
    pub truncated: bool,
    pub elapsed_ms: f64,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
}

struct ReadOnlySandboxGuard<'a> {
    conn: &'a Connection,
    toggle_query_only: bool,
    prev_len_limit: i32,
    prev_expr_limit: i32,
    prev_compound_limit: i32,
}

impl<'a> ReadOnlySandboxGuard<'a> {
    fn enter(conn: &'a Connection, deadline: Instant, toggle_query_only: bool) -> Result<Self> {
        if toggle_query_only {
            conn.execute_batch("PRAGMA query_only = ON;")?;
        }
        let prev_len_limit = conn.set_limit(Limit::SQLITE_LIMIT_LENGTH, SQL_MAX_VALUE_BYTES);
        let prev_expr_limit = conn.set_limit(Limit::SQLITE_LIMIT_EXPR_DEPTH, 100);
        let prev_compound_limit = conn.set_limit(Limit::SQLITE_LIMIT_COMPOUND_SELECT, 20);

        conn.progress_handler(10_000, Some(move || Instant::now() >= deadline));
        conn.authorizer(Some(|ctx: AuthContext<'_>| -> Authorization {
            match ctx.action {
                AuthAction::Select | AuthAction::Recursive => Authorization::Allow,
                AuthAction::Read { table_name, .. } => {
                    // Block sqlite virtual pragma_* tables (e.g. pragma_database_list path leak)
                    if table_name.to_ascii_lowercase().starts_with("pragma_") {
                        Authorization::Deny
                    } else {
                        Authorization::Allow
                    }
                }
                AuthAction::Function { function_name } => {
                    let f = function_name.to_ascii_lowercase();
                    if f == "load_extension" || f == "sqlite_source_id" {
                        Authorization::Deny
                    } else {
                        Authorization::Allow
                    }
                }
                _ => Authorization::Deny,
            }
        }));

        Ok(Self {
            conn,
            toggle_query_only,
            prev_len_limit,
            prev_expr_limit,
            prev_compound_limit,
        })
    }
}

impl Drop for ReadOnlySandboxGuard<'_> {
    fn drop(&mut self) {
        self.conn.authorizer(None::<fn(AuthContext<'_>) -> Authorization>);
        self.conn.progress_handler(0, None::<fn() -> bool>);
        self.conn.set_limit(Limit::SQLITE_LIMIT_LENGTH, self.prev_len_limit);
        self.conn.set_limit(Limit::SQLITE_LIMIT_EXPR_DEPTH, self.prev_expr_limit);
        self.conn
            .set_limit(Limit::SQLITE_LIMIT_COMPOUND_SELECT, self.prev_compound_limit);
        if self.toggle_query_only {
            let _ = self.conn.execute_batch("PRAGMA query_only = OFF;");
        }
    }
}

/// Tokenize SQL skipping comments & all SQLite quote styles (`'`, `"`, `[...]`, `` `...` ``),
/// reject multi-statements and any DML/DDL/PRAGMA/ATTACH keyword, and enforce `SELECT`/`WITH`/`EXPLAIN`.
fn validate_readonly_sql(sql: &str) -> Result<String> {
    let trimmed = sql.trim();
    if trimmed.is_empty() {
        return Err(RolloutError::QueryParse("empty SQL query".into()));
    }

    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut words: Vec<String> = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        // Whitespace
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `--`
        if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(RolloutError::QueryParse(
                    "unclosed block comment in SQL".into(),
                ));
            }
            continue;
        }
        // Single-quoted string `'...'`
        if b == b'\'' {
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\'' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(RolloutError::QueryParse(
                    "unclosed single-quoted literal in SQL".into(),
                ));
            }
            continue;
        }
        // Double-quoted identifier `"..."`
        if b == b'"' {
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(RolloutError::QueryParse(
                    "unclosed double-quoted identifier in SQL".into(),
                ));
            }
            continue;
        }
        // Bracketed SQLite identifier `[...]`
        if b == b'[' {
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b']' {
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(RolloutError::QueryParse(
                    "unclosed bracketed identifier in SQL".into(),
                ));
            }
            continue;
        }
        // Backtick SQLite identifier `` `...` ``
        if b == b'`' {
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'`' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'`' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(RolloutError::QueryParse(
                    "unclosed backtick identifier in SQL".into(),
                ));
            }
            continue;
        }
        // Semicolon: only allowed as trailing terminator
        if b == b';' {
            let rest = trimmed[i + 1..].trim();
            if !rest.is_empty() {
                return Err(RolloutError::UnsafeQuery(
                    "multiple SQL statements are not allowed".into(),
                ));
            }
            i += 1;
            continue;
        }
        // Bare keyword/identifier
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            words.push(trimmed[start..i].to_ascii_uppercase());
            continue;
        }
        i += 1;
    }

    let first = words
        .first()
        .ok_or_else(|| RolloutError::QueryParse("SQL contains only comments".into()))?;
    if !matches!(first.as_str(), "SELECT" | "WITH" | "EXPLAIN") {
        return Err(RolloutError::UnsafeQuery(format!(
            "only read-only SELECT/WITH/EXPLAIN queries are allowed (got '{first}')"
        )));
    }

    // Reject DML/DDL/PRAGMA/ATTACH anywhere as bare keywords (catches `WITH cte AS (...) DELETE FROM runs`)
    for w in &words {
        if matches!(
            w.as_str(),
            "INSERT"
                | "UPDATE"
                | "DELETE"
                | "DROP"
                | "ALTER"
                | "CREATE"
                | "REPLACE"
                | "ATTACH"
                | "DETACH"
                | "PRAGMA"
                | "VACUUM"
                | "REINDEX"
                | "BEGIN"
                | "COMMIT"
                | "ROLLBACK"
        ) || w.starts_with("PRAGMA_")
        {
            return Err(RolloutError::UnsafeQuery(format!(
                "disallowed SQL keyword or table '{w}' in read-only query"
            )));
        }
    }

    Ok(trimmed.trim_end_matches(';').trim().to_string())
}

fn value_ref_to_json(v: ValueRef<'_>) -> Value {
    match v {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(i) => json!(i),
        ValueRef::Real(f) => {
            if f.is_finite() {
                json!(f)
            } else {
                Value::Null
            }
        }
        ValueRef::Text(t) => json!(String::from_utf8_lossy(t)),
        ValueRef::Blob(b) => json!(format!("<blob {} bytes>", b.len())),
    }
}

fn strip_leading_sql_comments(s: &str) -> &str {
    let mut cur = s.trim_start();
    loop {
        if let Some(rest) = cur.strip_prefix("--") {
            if let Some(nl) = rest.find('\n') {
                cur = rest[nl + 1..].trim_start();
                continue;
            }
            return "";
        }
        if let Some(rest) = cur.strip_prefix("/*") {
            if let Some(end) = rest.find("*/") {
                cur = rest[end + 2..].trim_start();
                continue;
            }
        }
        return cur;
    }
}

fn re_seq_match() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)^(?:SEQ_MATCH|TRAJECTORY)\s+(?:'([^']+)'|"([^"]+)")(?:\s+LIMIT\s+(\d+))?\s*;?$"#)
            .unwrap()
    })
}

fn re_where_trajectory() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)\bTRAJECTORY\s+(?:'([^']+)'|"([^"]+)")"#).unwrap()
    })
}

fn re_show_tree() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)^SHOW\s+TREE\s+(?:'([^']+)'|"([^"]+)")\s*;?$"#).unwrap()
    })
}

fn re_analyze_cache() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)^ANALYZE\s+CACHE\s+(?:'([^']+)'|"([^"]+)")\s*;?$"#).unwrap()
    })
}

fn re_diff() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?is)^DIFF(?:\s+TRAJECTORIES)?\s+(?:'([^']+)'|"([^"]+)")\s+VS\s+(?:'([^']+)'|"([^"]+)")\s*;?$"#,
        )
        .unwrap()
    })
}

fn re_diverge() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?is)^DIVERGE\s+(?:'([^']+)'|"([^"]+)")\s+VS\s+(?:'([^']+)'|"([^"]+)")\s*;?$"#,
        )
        .unwrap()
    })
}

fn re_top_errors() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?is)^TOP\s+ERRORS(?:\s+DATASET\s+(?:'([^']+)'|"([^"]+)"))?(?:\s+TASK\s+(?:'([^']+)'|"([^"]+)"))?(?:\s+LIMIT\s+([^\s;]+))?\s*;?$"#,
        )
        .unwrap()
    })
}

fn re_fork() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)^FORK\s+(?:'([^']+)'|"([^"]+)")\s+AT\s+STEP\s+([^\s;]+)\s*;?$"#).unwrap()
    })
}

fn re_mine_dpo() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?is)^MINE\s+DPO\s+PAIRS(?:\s+DATASET\s+(?:'([^']+)'|"([^"]+)"))?(?:\s+MIN_MARGIN\s+([^\s;]+))?(?:\s+LIMIT\s+([^\s;]+))?\s*;?$"#,
        )
        .unwrap()
    })
}

fn re_hybrid_search() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)^HYBRID\s+SEARCH\s+(?:'([^']+)'|"([^"]+)")(?:\s+LIMIT\s+([^\s;]+))?\s*;?$"#)
            .unwrap()
    })
}

fn cap_either<'a>(caps: &'a regex::Captures<'a>, g1: usize, g2: usize) -> Option<&'a str> {
    caps.get(g1).or_else(|| caps.get(g2)).map(|m| m.as_str())
}

fn sql_quote_literal(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

impl RolloutStore {
    /// Execute a safe read-only SQL query (`SELECT` / `WITH` / `EXPLAIN`).
    /// Also supports inline `TRAJECTORY '<pattern>'` predicates inside `WHERE` clauses!
    pub fn execute_sql(&self, sql: &str, max_rows: Option<usize>) -> Result<QueryResult> {
        let start = Instant::now();

        // Rewrite any inline `TRAJECTORY '<pattern>'` predicate into `run_id IN (...)` BEFORE validation!
        let mut rewritten = sql.to_string();
        if re_where_trajectory().is_match(&rewritten) {
            let mut replacements: Vec<(std::ops::Range<usize>, String)> = Vec::new();
            for caps in re_where_trajectory().captures_iter(&rewritten) {
                let m = caps.get(0).unwrap();
                let pat = cap_either(&caps, 1, 2).unwrap();
                let hits = self.seq_match(pat, 500)?;
                let pred = if hits.is_empty() {
                    "(1 = 0)".to_string()
                } else {
                    let ids = hits
                        .iter()
                        .map(|h| sql_quote_literal(&h.run_id))
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("(run_id IN ({ids}))")
                };
                replacements.push((m.range(), pred));
            }
            for (range, pred) in replacements.into_iter().rev() {
                rewritten.replace_range(range, &pred);
            }
        }

        let clean_sql = validate_readonly_sql(&rewritten)?;
        let cap = max_rows.unwrap_or(DEFAULT_MAX_ROWS).clamp(1, HARD_MAX_ROWS);

        let deadline = Instant::now() + Duration::from_millis(SQL_TIMEOUT_MS);
        let (columns, rows, truncated) = if let Some(ro_mutex) = &self.ro_conn {
            let conn = ro_mutex.lock();
            run_sandboxed_query(&conn, &clean_sql, cap, deadline, false)?
        } else {
            let conn = self.conn.lock();
            run_sandboxed_query(&conn, &clean_sql, cap, deadline, true)?
        };

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let row_count = rows.len();
        Ok(QueryResult {
            kind: "sql".into(),
            columns,
            rows,
            row_count,
            truncated,
            elapsed_ms,
            summary: format!("{row_count} rows returned in {elapsed_ms:.2} ms"),
            payload: None,
        })
    }

    /// Execute any ATQL or read-only SQL statement and return a unified tabular + structured result.
    pub fn execute_atql(&self, query: &str, max_rows: Option<usize>) -> Result<QueryResult> {
        let trimmed = strip_leading_sql_comments(query.trim());
        let start = Instant::now();

        if let Some(caps) = re_seq_match().captures(trimmed) {
            let pat = cap_either(&caps, 1, 2).unwrap();
            let lim: u32 = match caps.get(3) {
                Some(m) => m
                    .as_str()
                    .parse()
                    .map_err(|_| RolloutError::QueryParse(format!("invalid LIMIT '{}'", m.as_str())))?,
                None => 100,
            };
            let hits = self.seq_match(pat, lim)?;
            let rows: Vec<Vec<Value>> = hits
                .iter()
                .map(|h| {
                    vec![
                        json!(h.run_id),
                        json!(h.run_name),
                        json!(h.model),
                        json!(h.status.as_str()),
                        json!(h.reward),
                        json!(h.matched_step_indices),
                        json!(h.matched_summary),
                    ]
                })
                .collect();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "seq_match".into(),
                columns: vec![
                    "run_id".into(),
                    "name".into(),
                    "model".into(),
                    "status".into(),
                    "reward".into(),
                    "matched_steps".into(),
                    "matched_summary".into(),
                ],
                row_count: rows.len(),
                rows,
                truncated: false,
                elapsed_ms,
                summary: format!("{} trajectories matched '{}'", hits.len(), pat),
                payload: Some(serde_json::to_value(&hits)?),
            });
        }

        if let Some(caps) = re_show_tree().captures(trimmed) {
            let run_id = cap_either(&caps, 1, 2).unwrap();
            let detail = self.get_run_detail(run_id)?;
            let rows: Vec<Vec<Value>> = detail
                .steps
                .iter()
                .map(|s| {
                    vec![
                        json!(s.step_index),
                        json!(s.kind.as_str()),
                        json!(s.tool_name.as_deref().unwrap_or(&s.name)),
                        json!(s.status.as_str()),
                        json!(s.input_tokens),
                        json!(s.output_tokens),
                        json!(s.cached_tokens),
                        json!(s.duration_ms),
                        json!(s.error_message),
                    ]
                })
                .collect();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "show_tree".into(),
                columns: vec![
                    "step".into(),
                    "kind".into(),
                    "name".into(),
                    "status".into(),
                    "in_tok".into(),
                    "out_tok".into(),
                    "cached_tok".into(),
                    "duration_ms".into(),
                    "error".into(),
                ],
                row_count: rows.len(),
                rows,
                truncated: false,
                elapsed_ms,
                summary: format!("Run '{}' ({} steps)", run_id, detail.steps.len()),
                payload: Some(serde_json::to_value(&detail)?),
            });
        }

        if let Some(caps) = re_analyze_cache().captures(trimmed) {
            let run_id = cap_either(&caps, 1, 2).unwrap();
            let report = self.analyze_cache(run_id)?;
            let rows: Vec<Vec<Value>> = report
                .turns
                .iter()
                .map(|t| {
                    vec![
                        json!(t.step_index),
                        json!(t.cause),
                        json!(t.busted),
                        json!(t.divergence_message_index),
                        json!(t.input_tokens),
                        json!(t.cached_tokens),
                        json!(t.wasted_tokens),
                        json!((t.wasted_cost_usd * 10000.0).round() / 10000.0),
                        json!(t.explanation),
                    ]
                })
                .collect();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "analyze_cache".into(),
                columns: vec![
                    "step".into(),
                    "cause".into(),
                    "busted".into(),
                    "div_msg_idx".into(),
                    "in_tok".into(),
                    "cached_tok".into(),
                    "wasted_tok".into(),
                    "wasted_usd".into(),
                    "explanation".into(),
                ],
                row_count: rows.len(),
                rows,
                truncated: false,
                elapsed_ms,
                summary: format!(
                    "{} busts across {} LLM turns ({:.1}% hit rate, ${:.4} wasted)",
                    report.bust_count,
                    report.total_llm_turns,
                    report.cache_hit_rate * 100.0,
                    report.total_wasted_cost_usd
                ),
                payload: Some(serde_json::to_value(&report)?),
            });
        }

        if let Some(caps) = re_diff().captures(trimmed) {
            let a = cap_either(&caps, 1, 2).unwrap();
            let b = cap_either(&caps, 3, 4).unwrap();
            let diff = self.diff_trajectories(a, b)?;
            let rows: Vec<Vec<Value>> = diff
                .rows
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    vec![
                        json!(i),
                        json!(r.op),
                        json!(r.left.as_ref().map(|s| format!("{}:{}", s.kind.as_str(), s.name))),
                        json!(r.right.as_ref().map(|s| format!("{}:{}", s.kind.as_str(), s.name))),
                        json!(r.detail),
                    ]
                })
                .collect();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "diff".into(),
                columns: vec![
                    "row".into(),
                    "op".into(),
                    "left_step".into(),
                    "right_step".into(),
                    "detail".into(),
                ],
                row_count: rows.len(),
                rows,
                truncated: false,
                elapsed_ms,
                summary: format!(
                    "Diff {a} vs {b}: {} equal, {} modified, +{} / -{}",
                    diff.equal_steps, diff.modified_steps, diff.inserted_steps, diff.deleted_steps
                ),
                payload: Some(serde_json::to_value(&diff)?),
            });
        }

        if let Some(caps) = re_diverge().captures(trimmed) {
            let a = cap_either(&caps, 1, 2).unwrap();
            let b = cap_either(&caps, 3, 4).unwrap();
            let div = self.diverge(a, b)?;
            let rows: Vec<Vec<Value>> = div
                .diff
                .rows
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    vec![
                        json!(i),
                        json!(r.op),
                        json!(r.left.as_ref().map(|s| s.name.clone())),
                        json!(r.right.as_ref().map(|s| s.name.clone())),
                        json!(r.detail),
                    ]
                })
                .collect();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "diverge".into(),
                columns: vec![
                    "row".into(),
                    "op".into(),
                    "pass_step".into(),
                    "fail_step".into(),
                    "detail".into(),
                ],
                row_count: rows.len(),
                rows,
                truncated: false,
                elapsed_ms,
                summary: div.summary.clone(),
                payload: Some(serde_json::to_value(&div)?),
            });
        }

        if let Some(caps) = re_top_errors().captures(trimmed) {
            let ds = cap_either(&caps, 1, 2);
            let tid = cap_either(&caps, 3, 4);
            let lim: u32 = match caps.get(5) {
                Some(m) => m
                    .as_str()
                    .parse()
                    .map_err(|_| RolloutError::QueryParse(format!("invalid LIMIT '{}'", m.as_str())))?,
                None => 25,
            };
            let errs = self.top_errors(ds, tid, lim)?;
            let rows: Vec<Vec<Value>> = errs
                .iter()
                .map(|e| {
                    vec![
                        json!(e.tool_name),
                        json!(e.error_signature),
                        json!(e.occurrence_count),
                        json!(e.failing_run_count),
                        json!(e.passing_run_count),
                        json!((e.failing_run_rate * 1000.0).round() / 10.0),
                    ]
                })
                .collect();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "top_errors".into(),
                columns: vec![
                    "tool".into(),
                    "error_signature".into(),
                    "occurrences".into(),
                    "failing_runs".into(),
                    "passing_runs".into(),
                    "fail_rate_pct".into(),
                ],
                row_count: rows.len(),
                rows,
                truncated: false,
                elapsed_ms,
                summary: format!("{} error clusters ranked", errs.len()),
                payload: Some(serde_json::to_value(&errs)?),
            });
        }

        if let Some(caps) = re_fork().captures(trimmed) {
            let run_id = cap_either(&caps, 1, 2).unwrap();
            let raw_step = caps.get(3).unwrap().as_str();
            let at_step: u32 = raw_step.parse().map_err(|_| {
                RolloutError::QueryParse(format!("invalid fork step '{raw_step}'"))
            })?;
            let forked = self.fork_run(run_id, at_step, None)?;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "fork".into(),
                columns: vec![
                    "fork_id".into(),
                    "parent_run_id".into(),
                    "child_run_id".into(),
                    "fork_step".into(),
                    "reconstructed_messages".into(),
                    "tool_cassettes".into(),
                ],
                rows: vec![vec![
                    json!(forked.fork.fork_id),
                    json!(forked.fork.parent_run_id),
                    json!(forked.fork.child_run_id),
                    json!(forked.fork.fork_step),
                    json!(forked.reconstructed_messages.len()),
                    json!(forked.tool_cassettes.len()),
                ]],
                row_count: 1,
                truncated: false,
                elapsed_ms,
                summary: format!(
                    "CoW forked '{}' at step {} -> '{}'",
                    run_id, at_step, forked.fork.child_run_id
                ),
                payload: Some(serde_json::to_value(&forked)?),
            });
        }

        if let Some(caps) = re_mine_dpo().captures(trimmed) {
            let ds = cap_either(&caps, 1, 2);
            let min_margin: f64 = match caps.get(3) {
                Some(m) => m.as_str().parse().map_err(|_| {
                    RolloutError::QueryParse(format!("invalid MIN_MARGIN '{}'", m.as_str()))
                })?,
                None => 0.2,
            };
            let lim: u32 = match caps.get(4) {
                Some(m) => m
                    .as_str()
                    .parse()
                    .map_err(|_| RolloutError::QueryParse(format!("invalid LIMIT '{}'", m.as_str())))?,
                None => 100,
            };
            let pairs = self.mine_dpo_pairs(ds, min_margin, lim)?;
            let rows: Vec<Vec<Value>> = pairs
                .iter()
                .map(|p| {
                    vec![
                        json!(p.group_id),
                        json!(p.chosen_run_id),
                        json!(p.rejected_run_id),
                        json!(p.chosen_reward),
                        json!(p.rejected_reward),
                        json!(p.reward_margin),
                    ]
                })
                .collect();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "mine_dpo".into(),
                columns: vec![
                    "group_id".into(),
                    "chosen_run_id".into(),
                    "rejected_run_id".into(),
                    "chosen_reward".into(),
                    "rejected_reward".into(),
                    "margin".into(),
                ],
                row_count: rows.len(),
                rows,
                truncated: false,
                elapsed_ms,
                summary: format!("Mined {} DPO preference pairs", pairs.len()),
                payload: Some(serde_json::to_value(&pairs)?),
            });
        }

        if let Some(caps) = re_hybrid_search().captures(trimmed) {
            let q = cap_either(&caps, 1, 2).unwrap();
            let lim: u32 = match caps.get(3) {
                Some(m) => m
                    .as_str()
                    .parse()
                    .map_err(|_| RolloutError::QueryParse(format!("invalid LIMIT '{}'", m.as_str())))?,
                None => 25,
            };
            let hits = self.hybrid_search(q, lim, None, None)?;
            let rows: Vec<Vec<Value>> = hits
                .iter()
                .map(|h| {
                    vec![
                        json!(h.run_id),
                        json!(h.step_index),
                        json!(h.kind),
                        json!(h.tool_name.as_deref().unwrap_or(&h.name)),
                        json!(h.matched_by),
                        json!(h.rrf_score),
                        json!(h.vector_score),
                        json!(h.snippet),
                    ]
                })
                .collect();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok(QueryResult {
                kind: "hybrid_search".into(),
                columns: vec![
                    "run_id".into(),
                    "step".into(),
                    "kind".into(),
                    "name".into(),
                    "matched_by".into(),
                    "rrf_score".into(),
                    "vec_sim".into(),
                    "snippet".into(),
                ],
                row_count: rows.len(),
                rows,
                truncated: false,
                elapsed_ms,
                summary: format!("{} hybrid RRF hits for '{}'", hits.len(), q),
                payload: Some(serde_json::to_value(&hits)?),
            });
        }

        // Fall back to safe read-only SQL execution (including `WHERE TRAJECTORY '...'`)
        self.execute_sql(query, max_rows)
    }
}

fn run_sandboxed_query(
    conn: &Connection,
    clean_sql: &str,
    cap: usize,
    deadline: Instant,
    toggle_query_only: bool,
) -> Result<(Vec<String>, Vec<Vec<Value>>, bool)> {
    let _guard = ReadOnlySandboxGuard::enter(conn, deadline, toggle_query_only)?;
    let mut stmt = conn.prepare(clean_sql)?;
    let col_count = stmt.column_count();
    let columns: Vec<String> = (0..col_count)
        .map(|i| stmt.column_name(i).unwrap_or("col").to_string())
        .collect();

    let mut rows_iter = stmt.query([])?;
    let mut rows = Vec::new();
    let mut truncated = false;

    while let Some(row) = rows_iter.next()? {
        if rows.len() >= cap {
            truncated = true;
            break;
        }
        let mut vals = Vec::with_capacity(col_count);
        for c in 0..col_count {
            vals.push(value_ref_to_json(row.get_ref(c)?));
        }
        rows.push(vals);
    }
    Ok((columns, rows, truncated))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{IngestRunRequest, RunStatus, StepInput, StepKind};
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    #[test]
    fn sql_blocks_mutations_cte_dml_pragma_leaks_and_zeroblob_oom() {
        let dir = tempdir().unwrap();
        let store = RolloutStore::open(dir.path().join("sec.db")).unwrap();

        // Standard DML/DDL/PRAGMA/ATTACH blocks
        assert!(matches!(
            store.execute_sql("DELETE FROM runs", None),
            Err(RolloutError::UnsafeQuery(_))
        ));
        assert!(matches!(
            store.execute_sql("DROP TABLE runs", None),
            Err(RolloutError::UnsafeQuery(_))
        ));
        assert!(matches!(
            store.execute_sql("PRAGMA query_only = OFF", None),
            Err(RolloutError::UnsafeQuery(_))
        ));
        assert!(matches!(
            store.execute_sql("ATTACH DATABASE ':memory:' AS aux", None),
            Err(RolloutError::UnsafeQuery(_))
        ));

        // CTE write bypass rejected as UnsafeQuery
        assert!(matches!(
            store.execute_sql("WITH cte AS (SELECT 1) DELETE FROM runs", None),
            Err(RolloutError::UnsafeQuery(_))
        ));

        // Bracketed identifier + quote smuggling rejected
        assert!(store
            .execute_sql("SELECT [a'] FROM runs; DELETE FROM runs -- '", None)
            .is_err());

        // Host path leak via pragma_database_list rejected!
        assert!(store
            .execute_sql("SELECT * FROM pragma_database_list", None)
            .is_err());

        // Single-opcode OOM bomb rejected by SQLITE_LIMIT_LENGTH!
        assert!(store
            .execute_sql("SELECT hex(zeroblob(50000000))", None)
            .is_err());

        // Safe queries succeed
        let ok = store
            .execute_sql("/* comment */ SELECT COUNT(*) AS cnt FROM runs;", None)
            .unwrap();
        assert_eq!(ok.row_count, 1);
        assert_eq!(ok.rows[0][0], json!(0));
    }

    #[test]
    fn atql_dispatcher_and_where_trajectory_integration() {
        let store = RolloutStore::open_in_memory().unwrap();
        store
            .ingest_run(IngestRunRequest {
                run_id: Some("atql_r1".into()),
                project: "swe".into(),
                dataset: Some("ds".into()),
                task_id: Some("t1".into()),
                name: Some("r1".into()),
                model: Some("gpt-4o".into()),
                status: Some(RunStatus::Error),
                reward: Some(0.0),
                parent_run_id: None,
                fork_step: None,
                tags: BTreeMap::new(),
                metadata: BTreeMap::new(),
                started_at: None,
                steps: vec![StepInput {
                    span_id: None,
                    parent_span_id: None,
                    step_index: 0,
                    kind: StepKind::Tool,
                    name: "bash".into(),
                    status: RunStatus::Error,
                    model: None,
                    tool_name: Some("bash".into()),
                    input_messages: vec![],
                    tools_schema: None,
                    input_text: None,
                    output_text: Some("fail".into()),
                    tool_calls: vec![],
                    error_message: Some("exit 1".into()),
                    input_tokens: 0,
                    output_tokens: 0,
                    cached_tokens: 0,
                    cost_usd: 0.0,
                    duration_ms: 10,
                    started_at: None,
                    token_ids: None,
                    logprobs: None,
                    loss_mask: None,
                    metadata: BTreeMap::new(),
                }],
            })
            .unwrap();

        // Standard ATQL commands
        assert_eq!(
            store
                .execute_atql("SEQ_MATCH 'TOOL(bash, ERROR)'", None)
                .unwrap()
                .row_count,
            1
        );
        assert_eq!(
            store
                .execute_atql("SHOW TREE 'atql_r1'", None)
                .unwrap()
                .row_count,
            1
        );
        assert_eq!(
            store
                .execute_atql("TOP ERRORS DATASET 'ds' TASK 't1' LIMIT 5", None)
                .unwrap()
                .row_count,
            1
        );
        assert_eq!(
            store
                .execute_atql("FORK 'atql_r1' AT STEP 0", None)
                .unwrap()
                .row_count,
            1
        );

        // SQL with inline WHERE TRAJECTORY '...'!
        let traj_sql = store
            .execute_atql(
                "SELECT run_id, project FROM runs WHERE project = 'swe' AND TRAJECTORY 'TOOL(bash, ERROR)'",
                None,
            )
            .unwrap();
        assert_eq!(traj_sql.row_count, 2); // original + fork both contain step 0 TOOL(bash, ERROR)
    }
}
