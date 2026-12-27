//! Hybrid BM25 + Quantized Dense Vector Search fused via Reciprocal Rank Fusion (`RRF`, k=60).
//!
//! Works 100% offline with zero external API keys using deterministic 256-dim Unicode character
//! n-gram + word + domain-synonym signed hash projections quantized to `int8` (256 bytes per step),
//! AND supports storing arbitrary external embeddings (`upsert_step_embedding`) isolated by `source`.

use crate::error::{Result, RolloutError};
use crate::store::RolloutStore;
use rusqlite::{params, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const BUILTIN_EMBED_DIM: usize = 256;
pub const MAX_EMBED_DIM: usize = 8192;
pub const RRF_K: f64 = 60.0;
pub const BUILTIN_SOURCE: &str = "builtin_ngram_256";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridSearchHit {
    pub span_id: String,
    pub run_id: String,
    pub run_name: String,
    pub step_index: u32,
    pub kind: String,
    pub name: String,
    pub tool_name: Option<String>,
    pub status: String,
    pub snippet: String,
    pub bm25_rank: Option<usize>,
    pub vector_rank: Option<usize>,
    pub vector_score: f64,
    pub rrf_score: f64,
    pub matched_by: String,
}

/// Domain concept clusters so semantic paraphrases (e.g. "network timeout retry" vs
/// "ECONNREFUSED socket unreachable on redis:6379" or "JWT expired 401") align strongly even with
/// zero exact word overlap.
const SYNONYM_CLUSTERS: &[(&str, &[&str])] = &[
    (
        "__concept_auth__",
        &[
            "auth", "authentication", "authorize", "jwt", "oauth", "token", "login", "credential",
            "password", "401", "403", "unauthorized", "forbidden", "session",
        ],
    ),
    (
        "__concept_network__",
        &[
            "timeout", "timed", "connection", "refused", "socket", "econnrefused", "dns",
            "unreachable", "retry", "network", "port", "redis", "502", "503", "504",
        ],
    ),
    (
        "__concept_test__",
        &[
            "test", "pytest", "unittest", "assert", "assertion", "assertionerror", "failing",
            "passed", "regression", "suite", "spec", "jest", "cargo",
        ],
    ),
    (
        "__concept_patch__",
        &[
            "patch", "diff", "edit", "fix", "bug", "syntax", "syntaxerror", "compile", "refactor",
            "file", "code", "line",
        ],
    ),
    (
        "__concept_db__",
        &[
            "sql", "sqlite", "postgres", "postgresql", "mysql", "database", "query", "schema",
            "migration", "index", "table", "deadlock", "wal",
        ],
    ),
    (
        "__concept_cache__",
        &[
            "cache", "kv", "prefix", "bust", "timestamp", "invalidate", "prompt", "reordered",
            "merkle", "cached",
        ],
    ),
];

fn hash_feature_projection(feature: &str, weight: f32, vec: &mut [f32; BUILTIN_EMBED_DIM]) {
    let h = blake3::hash(feature.as_bytes());
    let b = h.as_bytes();
    let d1 = (b[0] as usize) % BUILTIN_EMBED_DIM;
    let s1 = if (b[1] & 1) == 0 { 1.0f32 } else { -1.0f32 };
    let d2 = (b[2] as usize) % BUILTIN_EMBED_DIM;
    let s2 = if (b[3] & 1) == 0 { 1.0f32 } else { -1.0f32 };
    vec[d1] += s1 * weight;
    vec[d2] += s2 * (weight * 0.7);
}

/// Deterministic, offline 256-dim Unicode-safe L2-normalized dense embedding capturing:
/// - Word unigrams + character-safe prefix stems
/// - Word bigrams
/// - Unicode character 3-grams and 4-grams (typo, CJK/Unicode & identifier resilience)
/// - Bounded domain concept projections (paraphrase & failure-mode semantics)
pub fn embed_text_256(text: &str) -> Vec<f32> {
    let mut vec = [0.0f32; BUILTIN_EMBED_DIM];
    let lowered: String = text.chars().take(4000).collect::<String>().to_lowercase();

    let tokens: Vec<&str> = lowered
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .collect();

    let mut concept_hits: HashMap<&str, u32> = HashMap::new();

    for (idx, &tok) in tokens.iter().enumerate() {
        hash_feature_projection(&format!("w:{tok}"), 1.5, &mut vec);
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 5 {
            let prefix: String = chars[..5].iter().collect();
            hash_feature_projection(&format!("p:{prefix}"), 0.9, &mut vec);
        }
        if idx + 1 < tokens.len() {
            hash_feature_projection(&format!("b:{tok}_{}", tokens[idx + 1]), 1.1, &mut vec);
        }
        if chars.len() >= 3 {
            for win in chars.windows(3) {
                let g: String = win.iter().collect();
                hash_feature_projection(&format!("c3:{g}"), 0.35, &mut vec);
            }
        }
        if chars.len() >= 4 {
            for win in chars.windows(4) {
                let g: String = win.iter().collect();
                hash_feature_projection(&format!("c4:{g}"), 0.45, &mut vec);
            }
        }
        // Tightened concept matching (exact or >=5-char prefix) capped at 2 boosts per concept/doc
        for &(concept, words) in SYNONYM_CLUSTERS {
            let matched = words
                .iter()
                .any(|&w| tok == w || (w.len() >= 5 && tok.starts_with(w)));
            if matched {
                let count = concept_hits.entry(concept).or_insert(0);
                if *count < 3 {
                    *count += 1;
                    let w = 1.6 / (*count as f32).sqrt();
                    hash_feature_projection(concept, w, &mut vec);
                }
            }
        }
    }

    normalize_l2(&mut vec);
    vec.to_vec()
}

/// Overflow- and underflow-safe L2 normalization via `f64` `max_abs` rescaling.
pub fn normalize_l2(v: &mut [f32]) {
    let max_abs = v.iter().fold(0.0f64, |acc, &x| acc.max((x as f64).abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        return;
    }
    let scaled_sq: f64 = v
        .iter()
        .map(|&x| {
            let s = (x as f64) / max_abs;
            s * s
        })
        .sum();
    let norm = scaled_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        let denom = max_abs * norm;
        for x in v.iter_mut() {
            *x = ((*x as f64) / denom) as f32;
        }
    }
}

/// Quantize a normalized `f32` embedding vector to `(scale, Vec<u8>)` (signed `i8` bytes).
pub fn quantize_i8(v: &[f32]) -> Result<(f32, Vec<u8>)> {
    if v.is_empty() || v.len() > MAX_EMBED_DIM {
        return Err(RolloutError::InvalidInput(format!(
            "embedding dimension {} out of supported range 1..={MAX_EMBED_DIM}",
            v.len()
        )));
    }
    let mut norm_vec = Vec::with_capacity(v.len());
    for &x in v {
        if !x.is_finite() {
            return Err(RolloutError::InvalidInput(
                "embedding contains non-finite float".into(),
            ));
        }
        norm_vec.push(x);
    }
    normalize_l2(&mut norm_vec);

    let max_abs = norm_vec
        .iter()
        .fold(0.0f32, |acc, &x| acc.max(x.abs()))
        .max(1e-6);
    let scale = max_abs / 127.0;
    let bytes: Vec<u8> = norm_vec
        .iter()
        .map(|&x| ((x / scale).round().clamp(-127.0, 127.0) as i8) as u8)
        .collect();
    Ok((scale, bytes))
}

fn cosine_i8_vs_f32(q_norm: &[f32], doc_bytes: &[u8], doc_scale: f32) -> f64 {
    if q_norm.len() != doc_bytes.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    for (&qv, &db) in q_norm.iter().zip(doc_bytes.iter()) {
        dot += (qv as f64) * ((db as i8) as f64);
    }
    (dot * doc_scale as f64).clamp(-1.0, 1.0)
}

/// Sanitize free-text queries into safe Unicode-aware FTS5 `OR` token queries so punctuation
/// (`-`, `:`, `++`, quotes, unbalanced parens) never triggers FTS5 syntax errors.
pub(crate) fn sanitize_fts_query(raw: &str) -> Option<String> {
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for tok in raw.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if tok.chars().count() < 2 {
            continue;
        }
        let clean = tok.replace('"', "");
        if clean.is_empty() {
            continue;
        }
        let key = clean.to_lowercase();
        if seen.insert(key) {
            terms.push(format!("\"{clean}\""));
            if terms.len() >= 16 {
                break;
            }
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" OR "))
    }
}

pub(crate) fn upsert_step_embedding_tx(
    tx: &rusqlite::Transaction<'_>,
    span_id: &str,
    run_id: &str,
    text: &str,
) -> Result<()> {
    if text.trim().is_empty() {
        return Ok(());
    }
    let emb = embed_text_256(text);
    let (scale, blob) = quantize_i8(&emb)?;
    let mut stmt = tx.prepare_cached(
        "INSERT INTO step_embeddings (span_id, run_id, dim, scale, vec_i8, source)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(span_id, source) DO UPDATE SET
            dim = excluded.dim,
            scale = excluded.scale,
            vec_i8 = excluded.vec_i8",
    )?;
    stmt.execute(params![
        span_id,
        run_id,
        BUILTIN_EMBED_DIM as i64,
        scale as f64,
        &blob,
        BUILTIN_SOURCE
    ])?;
    Ok(())
}

impl RolloutStore {
    /// Store an arbitrary external dense embedding (`Vec<f32>`) for a step without clobbering
    /// the built-in offline embedding (`(span_id, source)` composite PK).
    pub fn upsert_step_embedding(
        &self,
        span_id: &str,
        embedding: &[f32],
        source: &str,
    ) -> Result<()> {
        let trimmed_source = source.trim();
        if trimmed_source.is_empty() || trimmed_source.len() > 128 {
            return Err(RolloutError::InvalidInput(
                "embedding source must be 1..=128 non-whitespace characters".into(),
            ));
        }
        if trimmed_source == BUILTIN_SOURCE {
            return Err(RolloutError::InvalidInput(format!(
                "source '{BUILTIN_SOURCE}' is reserved for RolloutDB built-in embeddings"
            )));
        }

        let (scale, blob) = quantize_i8(embedding)?;
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let run_id: String = tx
            .query_row(
                "SELECT run_id FROM steps WHERE span_id = ?1",
                params![span_id],
                |r| r.get(0),
            )
            .map_err(|_| RolloutError::NotFound(format!("step {span_id}")))?;
        tx.execute(
            "INSERT INTO step_embeddings (span_id, run_id, dim, scale, vec_i8, source)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(span_id, source) DO UPDATE SET
                dim = excluded.dim,
                scale = excluded.scale,
                vec_i8 = excluded.vec_i8",
            params![
                span_id,
                &run_id,
                embedding.len() as i64,
                scale as f64,
                &blob,
                trimmed_source
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Execute Hybrid BM25 + Quantized Dense Vector search fused with `RRF(k=60)`.
    /// Optionally accepts a caller-supplied `query_embedding` and `source` namespace;
    /// when `query_embedding` is provided without `source`, built-in embeddings are excluded so
    /// 256-dim external spaces never collide with `builtin_ngram_256`.
    pub fn hybrid_search(
        &self,
        query: &str,
        limit: u32,
        query_embedding: Option<&[f32]>,
        source: Option<&str>,
    ) -> Result<Vec<HybridSearchHit>> {
        let trimmed = query.trim();
        if trimmed.is_empty() && query_embedding.is_none() {
            return Ok(Vec::new());
        }
        let cap = limit.clamp(1, 200) as usize;
        let candidate_k = (cap * 4).clamp(40, 400);

        enum SourceFilter<'a> {
            Exact(&'a str),
            ExcludeBuiltin,
        }

        let clean_source = source.map(str::trim).filter(|s| !s.is_empty());

        // 1. Prepare normalized query vector & namespace filter
        let (q_vec, src_filter) = match query_embedding {
            Some(ext) => {
                if ext.is_empty() || ext.len() > MAX_EMBED_DIM {
                    return Err(RolloutError::InvalidInput(format!(
                        "query_embedding dimension {} out of supported range 1..={MAX_EMBED_DIM}",
                        ext.len()
                    )));
                }
                if ext.iter().any(|x| !x.is_finite()) {
                    return Err(RolloutError::InvalidInput(
                        "query_embedding must contain only finite floats".into(),
                    ));
                }
                let mut v = ext.to_vec();
                normalize_l2(&mut v);
                let filt = match clean_source {
                    Some(s) => SourceFilter::Exact(s),
                    None => SourceFilter::ExcludeBuiltin,
                };
                (v, filt)
            }
            None => (
                embed_text_256(trimmed),
                SourceFilter::Exact(clean_source.unwrap_or(BUILTIN_SOURCE)),
            ),
        };

        let conn = self.conn.lock();

        // 2. Lexical FTS5 BM25 ranked list
        let mut bm25_ranks: HashMap<String, usize> = HashMap::new();
        if let Some(fts_q) = sanitize_fts_query(trimmed) {
            let mut stmt = conn.prepare(
                "SELECT span_id FROM steps_fts
                 WHERE steps_fts MATCH ?1
                 ORDER BY bm25(steps_fts) ASC, span_id ASC
                 LIMIT ?2",
            )?;
            let ids: Vec<String> = stmt
                .query_map(params![&fts_q, candidate_k as i64], |r| r.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            for (idx, sid) in ids.into_iter().enumerate() {
                bm25_ranks.insert(sid, idx + 1);
            }
        }

        // 3. Streaming exact quantized cosine similarity scan (no bulk blob buffering!)
        let q_dim = q_vec.len() as i64;
        let mut best_vec_by_span: HashMap<String, f64> = HashMap::new();
        {
            let mut process_row = |sid: String, scale: f64, blob: &[u8]| {
                let sim = cosine_i8_vs_f32(&q_vec, blob, scale as f32);
                if sim > 0.05 {
                    best_vec_by_span
                        .entry(sid)
                        .and_modify(|prev| {
                            if sim > *prev {
                                *prev = sim;
                            }
                        })
                        .or_insert(sim);
                }
            };

            match src_filter {
                SourceFilter::Exact(src) => {
                    let mut stmt = conn.prepare(
                        "SELECT span_id, scale, vec_i8 FROM step_embeddings
                         WHERE dim = ?1 AND source = ?2",
                    )?;
                    let mut rows = stmt.query(params![q_dim, src])?;
                    while let Some(row) = rows.next()? {
                        let sid: String = row.get(0)?;
                        let scale: f64 = row.get(1)?;
                        let blob = row
                            .get_ref(2)?
                            .as_blob()
                            .map_err(|e| RolloutError::Codec(format!("invalid embedding blob: {e}")))?;
                        process_row(sid, scale, blob);
                    }
                }
                SourceFilter::ExcludeBuiltin => {
                    let mut stmt = conn.prepare(
                        "SELECT span_id, scale, vec_i8 FROM step_embeddings
                         WHERE dim = ?1 AND source != ?2",
                    )?;
                    let mut rows = stmt.query(params![q_dim, BUILTIN_SOURCE])?;
                    while let Some(row) = rows.next()? {
                        let sid: String = row.get(0)?;
                        let scale: f64 = row.get(1)?;
                        let blob = row
                            .get_ref(2)?
                            .as_blob()
                            .map_err(|e| RolloutError::Codec(format!("invalid embedding blob: {e}")))?;
                        process_row(sid, scale, blob);
                    }
                }
            }
        }

        let mut vec_scored: Vec<(String, f64)> = best_vec_by_span.into_iter().collect();
        vec_scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        vec_scored.truncate(candidate_k);

        let mut vec_ranks: HashMap<String, (usize, f64)> = HashMap::new();
        for (idx, (sid, sim)) in vec_scored.into_iter().enumerate() {
            vec_ranks.insert(sid, (idx + 1, sim));
        }

        // 4. Fuse via Reciprocal Rank Fusion: RRF(d) = sum(1 / (60 + rank_i(d)))
        let mut all_spans: HashMap<String, (Option<usize>, Option<usize>, f64, f64)> =
            HashMap::new();
        for (sid, r_bm25) in &bm25_ranks {
            let e = all_spans.entry(sid.clone()).or_insert((None, None, 0.0, 0.0));
            e.0 = Some(*r_bm25);
            e.3 += 1.0 / (RRF_K + *r_bm25 as f64);
        }
        for (sid, &(r_vec, sim)) in &vec_ranks {
            let e = all_spans.entry(sid.clone()).or_insert((None, None, 0.0, 0.0));
            e.1 = Some(r_vec);
            e.2 = sim;
            e.3 += 1.0 / (RRF_K + r_vec as f64);
        }

        let mut ranked: Vec<(String, Option<usize>, Option<usize>, f64, f64)> = all_spans
            .into_iter()
            .map(|(sid, (rb, rv, sim, rrf))| (sid, rb, rv, sim, rrf))
            .collect();
        ranked.sort_by(|a, b| {
            b.4.partial_cmp(&a.4)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(cap);

        // 5. Hydrate top hits with step & run metadata
        let mut out = Vec::with_capacity(ranked.len());
        let mut stmt = conn.prepare_cached(
            "SELECT s.run_id, r.name, s.step_index, s.kind, s.name, s.tool_name, s.status,
                    COALESCE(NULLIF(TRIM(s.error_message), ''), NULLIF(TRIM(s.output_text), ''), NULLIF(TRIM(s.input_text), ''), s.name)
             FROM steps s
             JOIN runs r ON r.run_id = s.run_id
             WHERE s.span_id = ?1",
        )?;

        for (sid, rb, rv, sim, rrf) in ranked {
            if let Ok((run_id, run_name, step_idx, kind, name, tool_name, status, raw_snip)) =
                stmt.query_row(params![&sid], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, Option<String>>(5)?,
                        r.get::<_, String>(6)?,
                        r.get::<_, String>(7)?,
                    ))
                })
            {
                let matched_by = match (rb.is_some(), rv.is_some()) {
                    (true, true) => "hybrid",
                    (true, false) => "bm25",
                    (false, true) => "vector",
                    (false, false) => "none",
                };
                out.push(HybridSearchHit {
                    span_id: sid,
                    run_id,
                    run_name,
                    step_index: step_idx.max(0) as u32,
                    kind,
                    name,
                    tool_name,
                    status,
                    snippet: raw_snip.chars().take(240).collect(),
                    bm25_rank: rb,
                    vector_rank: rv,
                    vector_score: (sim * 10000.0).round() / 10000.0,
                    rrf_score: (rrf * 100000.0).round() / 100000.0,
                    matched_by: matched_by.into(),
                });
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{IngestRunRequest, RunStatus, StepInput, StepKind};
    use std::collections::BTreeMap;

    #[test]
    fn hybrid_rrf_retrieves_semantic_paraphrases_unicode_extreme_norms_and_isolated_sources() {
        let store = RolloutStore::open_in_memory().unwrap();
        let mk_run = |id: &str, out: &str| IngestRunRequest {
            run_id: Some(id.into()),
            project: "p".into(),
            dataset: None,
            task_id: None,
            name: Some(id.into()),
            model: Some("gpt-4o".into()),
            status: Some(RunStatus::Error),
            reward: Some(0.0),
            parent_run_id: None,
            fork_step: None,
            tags: BTreeMap::new(),
            metadata: BTreeMap::new(),
            started_at: None,
            steps: vec![StepInput {
                span_id: Some(format!("sp_{id}")),
                parent_span_id: None,
                step_index: 0,
                kind: StepKind::Tool,
                name: "tool_exec".into(),
                status: RunStatus::Error,
                model: None,
                tool_name: Some("bash".into()),
                input_messages: vec![],
                tools_schema: None,
                input_text: None,
                output_text: Some(out.into()),
                tool_calls: vec![],
                error_message: Some(out.into()),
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
        };

        store
            .ingest_runs_batch(vec![
                mk_run("r_redis", "ECONNREFUSED socket unreachable on redis:6379"),
                mk_run("r_auth", "HTTP 401 Unauthorized: expired OAuth JWT credential"),
                mk_run("r_sql", "PostgreSQL deadlock detected in migration table"),
                mk_run("r_uni", "エラー発生: データベース接続がタイムアウト café naïve"),
            ])
            .unwrap();

        // 1. Semantic paraphrase query: zero exact words in common
        let pure_bm25 = store.search_steps_fts("network timeout retry", 10).unwrap();
        assert!(pure_bm25.is_empty());

        let hybrid = store.hybrid_search("network timeout retry", 5, None, None).unwrap();
        assert!(!hybrid.is_empty());
        assert_eq!(hybrid[0].run_id, "r_redis");
        assert_eq!(hybrid[0].matched_by, "vector");

        // 2. Non-ASCII Unicode search works without panicking on UTF-8 boundaries!
        let uni_hits = store.hybrid_search("データベース café", 5, None, None).unwrap();
        assert!(!uni_hits.is_empty());
        assert_eq!(uni_hits[0].run_id, "r_uni");

        // 3. FTS5 punctuation / syntax injection never fails with 500
        let _ = store.search_steps_fts("foo-bar C++ \"unclosed (a:b) OR NOT", 10).unwrap();

        // 4. Extreme magnitudes in normalize_l2 never overflow or underflow to zero
        let mut huge = vec![1e30f32, 1e30f32];
        normalize_l2(&mut huge);
        assert!((huge[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
        let mut tiny = vec![1e-25f32, 0.0f32];
        normalize_l2(&mut tiny);
        assert!((tiny[0] - 1.0).abs() < 1e-4);

        // 5. External 256-dim embedding coexists with builtin_ngram_256 and does not collide!
        let mut ext256 = vec![0.0f32; 256];
        ext256[0] = 1.0;
        store
            .upsert_step_embedding("sp_r_auth", &ext256, "openai_256")
            .unwrap();
        // Builtin search still finds r_auth via text!
        let builtin_still_works = store.hybrid_search("OAuth JWT", 5, None, None).unwrap();
        assert_eq!(builtin_still_works[0].run_id, "r_auth");
        // External query without source excludes builtin_ngram_256 so only sp_r_auth matches
        let ext_hits = store.hybrid_search("", 5, Some(&ext256), None).unwrap();
        assert_eq!(ext_hits.len(), 1);
        assert_eq!(ext_hits[0].run_id, "r_auth");

        // Reserved builtin source & oversized query_embedding rejected
        assert!(store.upsert_step_embedding("sp_r_auth", &ext256, BUILTIN_SOURCE).is_err());
        let huge_dim = vec![1.0f32; MAX_EMBED_DIM + 1];
        assert!(store.hybrid_search("", 5, Some(&huge_dim), None).is_err());

        // 6. Forked step inherits embeddings so forked runs are vector-searchable!
        let forked = store.fork_run("r_redis", 0, Some("r_redis_fork".into())).unwrap();
        let fork_hits = store.hybrid_search("network timeout retry", 10, None, None).unwrap();
        assert!(fork_hits.iter().any(|h| h.run_id == forked.child_run.run_id));
    }
}
