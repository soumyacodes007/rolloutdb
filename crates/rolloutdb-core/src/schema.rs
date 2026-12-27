use crate::error::Result;
use rusqlite::Connection;

pub const SCHEMA_SQL: &str = r#"
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS prefix_blocks (
    block_hash        TEXT PRIMARY KEY,
    role              TEXT NOT NULL,
    raw_bytes         INTEGER NOT NULL,
    compressed_bytes  INTEGER NOT NULL,
    payload_zstd      BLOB NOT NULL,
    ref_count         INTEGER NOT NULL DEFAULT 1,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id               TEXT PRIMARY KEY,
    project              TEXT NOT NULL,
    dataset              TEXT,
    task_id              TEXT,
    name                 TEXT NOT NULL,
    model                TEXT,
    status               TEXT NOT NULL,
    reward               REAL,
    parent_run_id        TEXT,
    fork_step            INTEGER,
    step_count           INTEGER NOT NULL DEFAULT 0,
    error_count          INTEGER NOT NULL DEFAULT 0,
    total_input_tokens   INTEGER NOT NULL DEFAULT 0,
    total_output_tokens  INTEGER NOT NULL DEFAULT 0,
    total_cached_tokens  INTEGER NOT NULL DEFAULT 0,
    total_cost_usd       REAL NOT NULL DEFAULT 0.0,
    total_duration_ms    INTEGER NOT NULL DEFAULT 0,
    tags_json            TEXT NOT NULL DEFAULT '{}',
    metadata_json        TEXT NOT NULL DEFAULT '{}',
    started_at           TEXT NOT NULL,
    created_at           TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_project_created ON runs(project, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_dataset_task ON runs(dataset, task_id);
CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model);
CREATE INDEX IF NOT EXISTS idx_runs_parent ON runs(parent_run_id);

CREATE TABLE IF NOT EXISTS steps (
    span_id              TEXT PRIMARY KEY,
    run_id               TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    parent_span_id       TEXT,
    step_index           INTEGER NOT NULL,
    kind                 TEXT NOT NULL,
    name                 TEXT NOT NULL,
    status               TEXT NOT NULL,
    model                TEXT,
    tool_name            TEXT,
    prefix_hash          TEXT,
    tools_schema_hash    TEXT,
    block_hashes_json    TEXT NOT NULL DEFAULT '[]',
    prefix_chain_json    TEXT NOT NULL DEFAULT '[]',
    raw_message_bytes    INTEGER NOT NULL DEFAULT 0,
    input_text           TEXT,
    output_text          TEXT,
    tool_calls_json      TEXT NOT NULL DEFAULT '[]',
    error_message        TEXT,
    input_tokens         INTEGER NOT NULL DEFAULT 0,
    output_tokens        INTEGER NOT NULL DEFAULT 0,
    cached_tokens        INTEGER NOT NULL DEFAULT 0,
    cost_usd             REAL NOT NULL DEFAULT 0.0,
    duration_ms          INTEGER NOT NULL DEFAULT 0,
    started_at           TEXT NOT NULL,
    token_ids_blob       BLOB,
    logprobs_blob        BLOB,
    loss_mask_blob       BLOB,
    metadata_json        TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_steps_run_idx ON steps(run_id, step_index);
CREATE INDEX IF NOT EXISTS idx_steps_kind_status ON steps(kind, status);
CREATE INDEX IF NOT EXISTS idx_steps_tool ON steps(tool_name);
CREATE INDEX IF NOT EXISTS idx_steps_prefix ON steps(prefix_hash);

CREATE TABLE IF NOT EXISTS evals (
    eval_id      TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    score        REAL NOT NULL,
    passed       INTEGER NOT NULL,
    reason       TEXT,
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evals_run ON evals(run_id);

CREATE TABLE IF NOT EXISTS forks (
    fork_id        TEXT PRIMARY KEY,
    parent_run_id  TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    child_run_id   TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    fork_step      INTEGER NOT NULL,
    created_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_forks_parent ON forks(parent_run_id);
CREATE INDEX IF NOT EXISTS idx_forks_child ON forks(child_run_id);

CREATE TABLE IF NOT EXISTS redaction_events (
    event_id     TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    span_id      TEXT,
    rule_name    TEXT NOT NULL,
    category     TEXT NOT NULL,
    mode         TEXT NOT NULL,
    match_count  INTEGER NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_redactions_run ON redaction_events(run_id);
CREATE INDEX IF NOT EXISTS idx_redactions_rule ON redaction_events(rule_name);
CREATE INDEX IF NOT EXISTS idx_redactions_created ON redaction_events(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_redactions_run_created ON redaction_events(run_id, created_at DESC);

-- Quantized i8 dense vector embeddings for offline + external hybrid RRF retrieval
CREATE TABLE IF NOT EXISTS step_embeddings (
    span_id   TEXT NOT NULL REFERENCES steps(span_id) ON DELETE CASCADE,
    run_id    TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    dim       INTEGER NOT NULL,
    scale     REAL NOT NULL,
    vec_i8    BLOB NOT NULL,
    source    TEXT NOT NULL DEFAULT 'builtin_ngram_256',
    PRIMARY KEY (span_id, source)
);

CREATE INDEX IF NOT EXISTS idx_step_embeddings_run ON step_embeddings(run_id);
CREATE INDEX IF NOT EXISTS idx_step_embeddings_dim_source ON step_embeddings(dim, source);

-- FTS5 BM25 full-text search index keyed by steps.rowid for O(log N) inserts/updates/deletes
CREATE VIRTUAL TABLE IF NOT EXISTS steps_fts USING fts5(
    span_id UNINDEXED,
    run_id UNINDEXED,
    name,
    tool_name,
    input_text,
    output_text,
    error_message,
    tokenize = 'unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_steps_ai AFTER INSERT ON steps BEGIN
    INSERT INTO steps_fts(rowid, span_id, run_id, name, tool_name, input_text, output_text, error_message)
    VALUES (
        new.rowid,
        new.span_id,
        new.run_id,
        new.name,
        COALESCE(new.tool_name, ''),
        COALESCE(new.input_text, ''),
        COALESCE(new.output_text, ''),
        COALESCE(new.error_message, '')
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_steps_ad AFTER DELETE ON steps BEGIN
    DELETE FROM steps_fts WHERE rowid = old.rowid;
END;

CREATE TRIGGER IF NOT EXISTS trg_steps_au AFTER UPDATE ON steps BEGIN
    DELETE FROM steps_fts WHERE rowid = old.rowid;
    INSERT INTO steps_fts(rowid, span_id, run_id, name, tool_name, input_text, output_text, error_message)
    VALUES (
        new.rowid,
        new.span_id,
        new.run_id,
        new.name,
        COALESCE(new.tool_name, ''),
        COALESCE(new.input_text, ''),
        COALESCE(new.output_text, ''),
        COALESCE(new.error_message, '')
    );
END;
"#;

pub fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(SCHEMA_SQL)?;
    Ok(())
}
