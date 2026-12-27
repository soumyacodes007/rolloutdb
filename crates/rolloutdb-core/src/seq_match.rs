//! Structural trajectory sequence matcher (`SEQ_MATCH` / `WHERE TRAJECTORY '...'`).
//!
//! Grammar examples:
//! - `LLM -> TOOL(bash) -> LLM`
//! - `TOOL(ERROR){>=3} >> LLM`
//! - `LLM -> TOOL(bash|pytest, ERROR){2} >> TOOL(write_file)`
//! - `AGENT >> TOOL(ERROR) -> LLM -> TOOL(OK)`
//!
//! Operators:
//! - `->` : immediately next step (`step[i+1]`)
//! - `>>` : eventually followed by (`step[j]` for some `j > i`)
//! Quantifiers:
//! - `{k}`    : exactly `k` consecutive matching steps
//! - `{>=k}`  : at least `k` consecutive matching steps
//! - `{a..b}` : between `a` and `b` inclusive consecutive matching steps
//! - `+`      : at least 1 consecutive matching step
//!
//! Matching uses an iterative bottom-up DP with O(1) suffix reachability for `>>`,
//! guaranteeing zero stack overflow and bounded polynomial complexity (O(A * N) for `>>`).

use crate::error::{Result, RolloutError};
use crate::models::{RunFilter, RunStatus, StepKind, StepRecord};
use crate::store::{load_steps_for_run, RolloutStore};
use serde::{Deserialize, Serialize};

pub const MAX_SEQ_ATOMS: usize = 64;
pub const MAX_SEQ_PATTERN_LEN: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqOp {
    /// Immediately adjacent step (`->`)
    Direct,
    /// Eventually followed by (`>>`)
    Eventually,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepPredicate {
    /// `None` means wildcard `*` (any kind)
    pub kind: Option<StepKind>,
    /// Optional allowed tool/step names (case-insensitive exact match or `*` glob, ORed)
    pub names: Vec<String>,
    /// Optional status filter (`OK`, `ERROR`, etc.)
    pub status: Option<RunStatus>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqAtom {
    pub predicate: StepPredicate,
    pub min_repeat: usize,
    pub max_repeat: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqPattern {
    pub raw: String,
    pub atoms: Vec<SeqAtom>,
    /// `ops.len() == atoms.len().saturating_sub(1)`: `ops[i]` connects `atoms[i]` to `atoms[i+1]`.
    pub ops: Vec<SeqOp>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeqMatchResult {
    pub run_id: String,
    pub run_name: String,
    pub project: String,
    pub model: Option<String>,
    pub status: RunStatus,
    pub reward: Option<f64>,
    pub step_count: u32,
    pub matched_step_indices: Vec<u32>,
    pub matched_summary: String,
}

fn name_matches_candidate(value: &str, cand: &str) -> bool {
    if cand.contains('*') {
        // Simple case-insensitive glob matching
        let v = value.to_ascii_lowercase();
        let p = cand.to_ascii_lowercase();
        let parts: Vec<&str> = p.split('*').collect();
        let mut idx = 0usize;
        for (i, part) in parts.iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            if i == 0 && !p.starts_with('*') {
                if !v.starts_with(part) {
                    return false;
                }
                idx = part.len();
            } else if i == parts.len() - 1 && !p.ends_with('*') {
                if !v[idx..].ends_with(part) {
                    return false;
                }
                idx = v.len();
            } else if let Some(pos) = v[idx..].find(part) {
                idx += pos + part.len();
            } else {
                return false;
            }
        }
        true
    } else {
        value.eq_ignore_ascii_case(cand)
    }
}

impl StepPredicate {
    pub fn matches(&self, step: &StepRecord) -> bool {
        if let Some(k) = self.kind {
            if step.kind != k {
                return false;
            }
        }
        if let Some(st) = self.status {
            let step_is_err = step.status == RunStatus::Error || step.error_message.is_some();
            match st {
                RunStatus::Error => {
                    if !step_is_err {
                        return false;
                    }
                }
                RunStatus::Ok => {
                    if step_is_err || step.status != RunStatus::Ok {
                        return false;
                    }
                }
                other => {
                    if step.status != other {
                        return false;
                    }
                }
            }
        }
        if !self.names.is_empty() {
            let tool = step.tool_name.as_deref().unwrap_or("");
            let name = step.name.as_str();
            let hit = self
                .names
                .iter()
                .any(|cand| name_matches_candidate(tool, cand) || name_matches_candidate(name, cand));
            if !hit {
                return false;
            }
        }
        true
    }
}

pub fn parse_seq_pattern(input: &str) -> Result<SeqPattern> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(RolloutError::QueryParse("empty SEQ_MATCH pattern".into()));
    }
    if trimmed.len() > MAX_SEQ_PATTERN_LEN {
        return Err(RolloutError::QueryParse(format!(
            "SEQ_MATCH pattern exceeds max length {MAX_SEQ_PATTERN_LEN}"
        )));
    }

    let mut atoms = Vec::new();
    let mut ops = Vec::new();
    let bytes = trimmed.as_bytes();
    let mut i = 0;

    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(RolloutError::QueryParse(
                "unexpected end of pattern after operator".into(),
            ));
        }

        let start = i;
        let mut paren_depth = 0usize;
        let mut brace_depth = 0usize;
        let mut found_op: Option<(usize, SeqOp)> = None;

        while i < bytes.len() {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => {
                    if paren_depth == 0 {
                        return Err(RolloutError::QueryParse("unmatched ')' in pattern".into()));
                    }
                    paren_depth -= 1;
                }
                b'{' if paren_depth == 0 => brace_depth += 1,
                b'}' if paren_depth == 0 => {
                    if brace_depth == 0 {
                        return Err(RolloutError::QueryParse("unmatched '}' in pattern".into()));
                    }
                    brace_depth -= 1;
                }
                b'-' if paren_depth == 0
                    && brace_depth == 0
                    && i + 1 < bytes.len()
                    && bytes[i + 1] == b'>' =>
                {
                    found_op = Some((i, SeqOp::Direct));
                    break;
                }
                b'>' if paren_depth == 0
                    && brace_depth == 0
                    && i + 1 < bytes.len()
                    && bytes[i + 1] == b'>' =>
                {
                    found_op = Some((i, SeqOp::Eventually));
                    break;
                }
                _ => {}
            }
            i += 1;
        }

        if paren_depth != 0 || brace_depth != 0 {
            return Err(RolloutError::QueryParse(
                "unclosed '(' or '{' in SEQ_MATCH pattern".into(),
            ));
        }

        let atom_str = match found_op {
            Some((end, _)) => trimmed[start..end].trim(),
            None => trimmed[start..].trim(),
        };
        atoms.push(parse_atom(atom_str)?);
        if atoms.len() > MAX_SEQ_ATOMS {
            return Err(RolloutError::QueryParse(format!(
                "SEQ_MATCH pattern exceeds maximum {MAX_SEQ_ATOMS} atoms"
            )));
        }

        match found_op {
            Some((pos, op)) => {
                ops.push(op);
                i = pos + 2;
            }
            None => break,
        }
    }

    Ok(SeqPattern {
        raw: trimmed.to_string(),
        atoms,
        ops,
    })
}

fn parse_atom(s: &str) -> Result<SeqAtom> {
    if s.is_empty() {
        return Err(RolloutError::QueryParse(
            "empty atom in SEQ_MATCH pattern".into(),
        ));
    }

    // Parse optional `(...)` qualifier BEFORE checking trailing quantifiers so `{` inside `(...)`
    // is never mistaken for a quantifier.
    let (kind_str, qual_str, suffix) = if let Some(open) = s.find('(') {
        let close = s[open..]
            .find(')')
            .map(|rel| open + rel)
            .ok_or_else(|| RolloutError::QueryParse(format!("unclosed '(' in '{s}'")))?;
        (
            s[..open].trim(),
            Some(s[open + 1..close].trim()),
            s[close + 1..].trim(),
        )
    } else if let Some(open_b) = s.find('{') {
        (s[..open_b].trim(), None, s[open_b..].trim())
    } else if let Some(stripped) = s.strip_suffix('+') {
        (stripped.trim(), None, "+")
    } else {
        (s.trim(), None, "")
    };

    let (min_repeat, max_repeat) = if suffix.is_empty() {
        (1usize, Some(1usize))
    } else if suffix == "+" {
        (1usize, None)
    } else if suffix.starts_with('{') && suffix.ends_with('}') {
        parse_quantifier(&suffix[1..suffix.len() - 1])?
    } else {
        return Err(RolloutError::QueryParse(format!(
            "unexpected trailing token '{suffix}' in '{s}'"
        )));
    };

    let kind = match kind_str.to_ascii_uppercase().as_str() {
        "*" | "ANY" => None,
        "AGENT" => Some(StepKind::Agent),
        "LLM" | "CHAT" => Some(StepKind::Llm),
        "TOOL" | "FUNCTION" => Some(StepKind::Tool),
        "MCP" => Some(StepKind::Mcp),
        "RETRIEVER" | "SEARCH" => Some(StepKind::Retriever),
        "GUARDRAIL" => Some(StepKind::Guardrail),
        "EVAL" => Some(StepKind::Eval),
        other => {
            return Err(RolloutError::QueryParse(format!(
                "unknown step kind '{other}' in SEQ_MATCH (expected AGENT, LLM, TOOL, MCP, RETRIEVER, GUARDRAIL, EVAL, or *)"
            )));
        }
    };

    let mut names = Vec::new();
    let mut status: Option<RunStatus> = None;

    if let Some(q) = qual_str {
        for part in q.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let parsed_status = match p.to_ascii_uppercase().as_str() {
                "ERROR" | "ERR" | "FAIL" | "FAILED" => Some(RunStatus::Error),
                "OK" | "SUCCESS" | "PASS" => Some(RunStatus::Ok),
                "RUNNING" => Some(RunStatus::Running),
                _ => None,
            };
            if let Some(st) = parsed_status {
                if let Some(prev) = status {
                    if prev != st {
                        return Err(RolloutError::QueryParse(format!(
                            "conflicting status qualifiers {:?} and {:?} in '{s}'",
                            prev, st
                        )));
                    }
                }
                status = Some(st);
            } else {
                for alt in p.split('|') {
                    let a = alt.trim().trim_matches('\'').trim_matches('"');
                    if !a.is_empty() {
                        names.push(a.to_string());
                    }
                }
            }
        }
    }

    Ok(SeqAtom {
        predicate: StepPredicate {
            kind,
            names,
            status,
        },
        min_repeat,
        max_repeat,
    })
}

fn parse_quantifier(q: &str) -> Result<(usize, Option<usize>)> {
    let q = q.trim();
    if let Some(rest) = q.strip_prefix(">=") {
        let k: usize = rest
            .trim()
            .parse()
            .map_err(|_| RolloutError::QueryParse(format!("invalid quantifier '{{{q}}}'")))?;
        if k == 0 {
            return Err(RolloutError::QueryParse("quantifier must be >= 1".into()));
        }
        Ok((k, None))
    } else if let Some((a, b)) = q.split_once("..") {
        let min_r: usize = a
            .trim()
            .parse()
            .map_err(|_| RolloutError::QueryParse(format!("invalid range '{{{q}}}'")))?;
        let max_r: usize = b
            .trim()
            .parse()
            .map_err(|_| RolloutError::QueryParse(format!("invalid range '{{{q}}}'")))?;
        if min_r == 0 || max_r < min_r {
            return Err(RolloutError::QueryParse(format!("invalid range '{{{q}}}'")));
        }
        Ok((min_r, Some(max_r)))
    } else {
        let k: usize = q
            .parse()
            .map_err(|_| RolloutError::QueryParse(format!("invalid quantifier '{{{q}}}'")))?;
        if k == 0 {
            return Err(RolloutError::QueryParse("quantifier must be >= 1".into()));
        }
        Ok((k, Some(k)))
    }
}

/// Match `pattern` against a single run's ordered steps using iterative bottom-up DP.
/// Returns the matched slice positions `Vec<usize>` (indices into `steps`) for the first match.
pub fn match_step_positions(pattern: &SeqPattern, steps: &[StepRecord]) -> Option<Vec<usize>> {
    let a_len = pattern.atoms.len();
    let n = steps.len();
    if a_len == 0 || n == 0 {
        return None;
    }

    // `dp[a][i] = Some((count_consumed, next_start_pos))`
    let mut dp: Vec<Vec<Option<(usize, usize)>>> = vec![vec![None; n]; a_len];
    let mut next_first_match: Vec<Option<usize>> = vec![None; n + 1];
    let mut next_last_match: Option<usize> = None;

    for a in (0..a_len).rev() {
        let atom = &pattern.atoms[a];
        // Precompute consecutive matching lengths backwards in O(N)
        let mut run_len = vec![0usize; n + 1];
        for i in (0..n).rev() {
            if atom.predicate.matches(&steps[i]) {
                run_len[i] = run_len[i + 1] + 1;
            }
        }

        for i in 0..n {
            let max_c = atom
                .max_repeat
                .map(|m| m.min(run_len[i]))
                .unwrap_or(run_len[i]);
            if max_c < atom.min_repeat {
                continue;
            }

            if a + 1 == a_len {
                dp[a][i] = Some((max_c, i + max_c));
            } else {
                match pattern.ops[a] {
                    SeqOp::Direct => {
                        // Greedy preference: largest count first
                        for c in (atom.min_repeat..=max_c).rev() {
                            let next_p = i + c;
                            if next_p < n && dp[a + 1][next_p].is_some() {
                                dp[a][i] = Some((c, next_p));
                                break;
                            }
                        }
                    }
                    SeqOp::Eventually => {
                        // O(1) check using `next_last_match` and `next_first_match`!
                        if let Some(last_cand) = next_last_match {
                            if last_cand >= i + atom.min_repeat {
                                let best_c = max_c.min(last_cand - i);
                                if let Some(cand) = next_first_match[i + best_c] {
                                    dp[a][i] = Some((best_c, cand));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Build O(N) suffix reachability tables for atom `a` to serve atom `a - 1`
        next_first_match.fill(None);
        next_last_match = None;
        let mut cur_first: Option<usize> = None;
        for i in (0..n).rev() {
            if dp[a][i].is_some() {
                cur_first = Some(i);
                if next_last_match.is_none() {
                    next_last_match = Some(i);
                }
            }
            next_first_match[i] = cur_first;
        }
    }

    let start_pos = (0..n).find(|&i| dp[0][i].is_some())?;
    let mut positions = Vec::new();
    let mut pos = start_pos;
    for a in 0..a_len {
        let (count, next_pos) = dp[a][pos]?;
        for k in 0..count {
            positions.push(pos + k);
        }
        pos = next_pos;
    }
    Some(positions)
}

/// Convenience wrapper returning matched `step_index` values.
pub fn match_steps(pattern: &SeqPattern, steps: &[StepRecord]) -> Option<Vec<u32>> {
    match_step_positions(pattern, steps)
        .map(|pos| pos.into_iter().map(|p| steps[p].step_index).collect())
}

impl RolloutStore {
    /// Execute a structural `SEQ_MATCH` pattern across runs without holding the DB mutex
    /// during CPU pattern matching and without silently truncating at 1,000 runs.
    pub fn seq_match(&self, pattern_str: &str, limit: u32) -> Result<Vec<SeqMatchResult>> {
        let pattern = parse_seq_pattern(pattern_str)?;
        let cap = limit.clamp(1, 500) as usize;
        let (runs, _) = self.list_runs_internal(&RunFilter::default(), None)?;

        let mut results = Vec::new();
        for run in runs {
            if results.len() >= cap {
                break;
            }
            // Acquire lock only to load steps, then release immediately before matching
            let steps = {
                let conn = self.conn.lock();
                load_steps_for_run(&conn, &run.run_id)?
            };
            if let Some(positions) = match_step_positions(&pattern, &steps) {
                let indices: Vec<u32> = positions.iter().map(|&p| steps[p].step_index).collect();
                let summary = positions
                    .iter()
                    .map(|&p| {
                        let s = &steps[p];
                        let label = s.tool_name.as_deref().unwrap_or(&s.name);
                        format!(
                            "#{} {}:{}({})",
                            s.step_index,
                            s.kind.as_str(),
                            label,
                            s.status.as_str()
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" -> ");
                results.push(SeqMatchResult {
                    run_id: run.run_id,
                    run_name: run.name,
                    project: run.project,
                    model: run.model,
                    status: run.status,
                    reward: run.reward,
                    step_count: run.step_count,
                    matched_step_indices: indices,
                    matched_summary: summary,
                });
            }
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use std::collections::BTreeMap;
    use std::time::Instant;

    fn mk_step(idx: u32, kind: StepKind, tool: Option<&str>, status: RunStatus) -> StepRecord {
        StepRecord {
            span_id: format!("sp_{idx}"),
            run_id: "r1".into(),
            parent_span_id: None,
            step_index: idx,
            kind,
            name: tool.unwrap_or(kind.as_str()).into(),
            status,
            model: None,
            tool_name: tool.map(str::to_string),
            prefix_hash: None,
            tools_schema_hash: None,
            tools_schema: None,
            block_hashes: vec![],
            prefix_chain: vec![],
            input_messages: vec![],
            input_text: None,
            output_text: None,
            tool_calls: vec![],
            error_message: if status == RunStatus::Error {
                Some("boom".into())
            } else {
                None
            },
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: 0,
            cost_usd: 0.0,
            duration_ms: 10,
            started_at: Utc::now(),
            token_ids: None,
            logprobs: None,
            loss_mask: None,
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn parses_and_matches_direct_eventually_wildcards_and_quantifiers() {
        let steps = vec![
            mk_step(0, StepKind::Llm, None, RunStatus::Ok),
            mk_step(1, StepKind::Tool, Some("bash"), RunStatus::Error),
            mk_step(2, StepKind::Tool, Some("bash"), RunStatus::Error),
            mk_step(3, StepKind::Tool, Some("bash"), RunStatus::Error),
            mk_step(4, StepKind::Llm, None, RunStatus::Ok),
            mk_step(5, StepKind::Tool, Some("write_file"), RunStatus::Ok),
        ];

        let p1 = parse_seq_pattern("LLM -> TOOL(bash, ERROR){>=3} -> LLM >> TOOL(write_file)").unwrap();
        assert_eq!(match_steps(&p1, &steps), Some(vec![0, 1, 2, 3, 4, 5]));

        let p2 = parse_seq_pattern("TOOL(ERROR){4}").unwrap();
        assert_eq!(match_steps(&p2, &steps), None);

        let p3 = parse_seq_pattern("TOOL(bash|pytest, ERROR){2..3} -> LLM").unwrap();
        assert_eq!(match_steps(&p3, &steps), Some(vec![1, 2, 3, 4]));

        // Exact matching prevents TOOL(sh) from false-matching "bash", while TOOL(*sh) matches
        let p_no_sub = parse_seq_pattern("TOOL(sh)").unwrap();
        assert_eq!(match_steps(&p_no_sub, &steps), None);
        let p_glob = parse_seq_pattern("TOOL(*sh) >> *").unwrap();
        assert!(match_steps(&p_glob, &steps).is_some());

        // Validation errors
        assert!(parse_seq_pattern("TOOL(OK, ERROR)").is_err());
        assert!(parse_seq_pattern("TOOL{0}").is_err());
        assert!(parse_seq_pattern("TOOL{3..1}").is_err());
        assert!(parse_seq_pattern("TOOL(bash").is_err());
    }

    #[test]
    fn adversarial_eventually_backtracking_completes_in_milliseconds_and_caps_atoms() {
        let steps: Vec<StepRecord> = (0..600)
            .map(|i| mk_step(i, StepKind::Llm, None, RunStatus::Ok))
            .collect();
        let pat = parse_seq_pattern("LLM+ >> LLM+ >> LLM+ >> LLM+ >> TOOL(missing)").unwrap();
        let t0 = Instant::now();
        assert_eq!(match_steps(&pat, &steps), None);
        assert!(
            t0.elapsed().as_millis() < 250,
            "seq_match took too long: {:?}",
            t0.elapsed()
        );

        // Atom cap prevents huge pattern DoS
        let too_many = std::iter::repeat_n("LLM", MAX_SEQ_ATOMS + 5)
            .collect::<Vec<_>>()
            .join(" -> ");
        assert!(parse_seq_pattern(&too_many).is_err());
    }
}
