//! Native Apache Parquet, GRPO/RLVR JSONL, Binary `.rlpack`, and DPO Preference Pair Exporter.

use crate::error::{Result, RolloutError};
use crate::models::{Message, RunFilter, RunSummary, StepRecord};
use crate::store::{load_steps_for_run, RolloutStore};
use crate::token_codec::{
    decode_logprobs, decode_loss_mask, decode_token_ids, encode_logprobs, encode_loss_mask,
    encode_token_ids,
};
use arrow_array::{
    ArrayRef, Float64Array, RecordBatch, StringArray, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

pub const RLPACK_MAGIC: &[u8; 4] = b"RLPK";
pub const RLPACK_VERSION: u16 = 1;
const RLPACK_MIN_RECORD_BYTES: usize = 16; // 4 length prefixes * 4 bytes

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RlExportOptions {
    pub project: Option<String>,
    pub dataset: Option<String>,
    pub min_reward: Option<f64>,
    pub nonzero_variance_only: bool,
    pub require_token_ids: bool,
    pub limit_runs: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrpoRecord {
    pub run_id: String,
    pub group_id: String,
    pub dataset: Option<String>,
    pub model: Option<String>,
    pub reward: f64,
    pub group_mean_reward: f64,
    pub group_std_reward: f64,
    pub advantage: f64,
    pub token_ids: Vec<u32>,
    pub logprobs: Vec<f32>,
    pub loss_mask: Vec<bool>,
    pub messages: Vec<Message>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrpoExportSummary {
    pub total_candidate_runs: usize,
    pub exported_records: usize,
    pub kept_groups: usize,
    pub dropped_zero_variance_groups: usize,
    pub exact_token_id_coverage: f64,
    pub total_tokens_exported: usize,
    pub truncated: bool,
    pub records: Vec<GrpoRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DpoPair {
    pub group_id: String,
    pub dataset: Option<String>,
    pub chosen_run_id: String,
    pub rejected_run_id: String,
    pub chosen_reward: f64,
    pub rejected_reward: f64,
    pub reward_margin: f64,
    pub shared_prompt: Vec<Message>,
    pub chosen_completion: String,
    pub rejected_completion: String,
    pub chosen_token_ids: Option<Vec<u32>>,
    pub rejected_token_ids: Option<Vec<u32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParquetExportStats {
    pub runs_exported: usize,
    pub steps_exported: usize,
    pub runs_bytes: u64,
    pub steps_bytes: u64,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RlPackHeader {
    run_id: String,
    group_id: String,
    dataset: Option<String>,
    model: Option<String>,
    reward: f64,
    #[serde(default)]
    group_mean_reward: f64,
    #[serde(default)]
    group_std_reward: f64,
    advantage: f64,
    messages: Vec<Message>,
}

struct PreparedRollout {
    run: RunSummary,
    reward: f64,
    token_ids: Vec<u32>,
    logprobs: Vec<f32>,
    loss_mask: Vec<bool>,
    messages: Vec<Message>,
}

impl RolloutStore {
    /// Export filtered `runs` and `steps` to native Zstd-compressed Apache Parquet files.
    /// Does not silently truncate to 100 runs when `filter.limit` is `None`.
    pub fn export_parquet<P: AsRef<Path>>(
        &self,
        filter: &RunFilter,
        runs_path: P,
        steps_path: P,
    ) -> Result<ParquetExportStats> {
        let (runs, truncated) = self.list_runs_internal(filter, None)?;
        let mut all_steps: Vec<StepRecord> = Vec::new();
        for r in &runs {
            let mut st = {
                let conn = self.conn.lock();
                load_steps_for_run(&conn, &r.run_id)?
            };
            all_steps.append(&mut st);
        }

        let runs_bytes = write_runs_parquet(&runs, runs_path.as_ref())?;
        let steps_bytes = write_steps_parquet(&all_steps, steps_path.as_ref())?;

        Ok(ParquetExportStats {
            runs_exported: runs.len(),
            steps_exported: all_steps.len(),
            runs_bytes,
            steps_bytes,
            truncated,
        })
    }

    /// Build packed GRPO / RLVR training records with exact `token_ids`, `logprobs`, `loss_mask`,
    /// per-group normalized advantage, and optional zero-variance group filtering.
    ///
    /// Eligible rollouts (including `require_token_ids`) are resolved BEFORE computing group
    /// mean/std/variance so dropped runs never skew advantage or allow zero-variance groups through.
    pub fn build_grpo_dataset(&self, opts: &RlExportOptions) -> Result<GrpoExportSummary> {
        if let Some(mr) = opts.min_reward {
            if !mr.is_finite() {
                return Err(RolloutError::InvalidInput("min_reward must be finite".into()));
            }
        }

        // Fetch without min_reward first so GRPO group mean/std reflect the true group distribution!
        let (runs, truncated) = self.list_runs_internal(
            &RunFilter {
                project: opts.project.clone(),
                dataset: opts.dataset.clone(),
                limit: opts.limit_runs,
                ..Default::default()
            },
            None,
        )?;

        let total_candidate_runs = runs.len();
        let mut groups: BTreeMap<String, Vec<PreparedRollout>> = BTreeMap::new();

        for run in runs {
            let Some(reward) = run.reward else {
                continue;
            };
            if !reward.is_finite() {
                continue;
            }
            let steps = {
                let conn = self.conn.lock();
                load_steps_for_run(&conn, &run.run_id)?
            };
            let mut token_ids = Vec::new();
            let mut logprobs = Vec::new();
            let mut loss_mask = Vec::new();

            for s in &steps {
                if let Some(tids) = &s.token_ids {
                    token_ids.extend_from_slice(tids);
                    if let Some(lps) = &s.logprobs {
                        logprobs.extend_from_slice(lps);
                    } else {
                        logprobs.extend(std::iter::repeat_n(0.0f32, tids.len()));
                    }
                    if let Some(mask) = &s.loss_mask {
                        loss_mask.extend_from_slice(mask);
                    } else {
                        loss_mask.extend(std::iter::repeat_n(true, tids.len()));
                    }
                }
            }

            if opts.require_token_ids && token_ids.is_empty() {
                continue;
            }

            let group_id = match (&run.dataset, &run.task_id) {
                (Some(d), Some(t)) => format!("{d}:{t}"),
                (None, Some(t)) => t.clone(),
                _ => run.run_id.clone(),
            };
            let messages = reconstruct_full_messages(&steps);

            groups.entry(group_id).or_default().push(PreparedRollout {
                run,
                reward,
                token_ids,
                logprobs,
                loss_mask,
                messages,
            });
        }

        let mut records = Vec::new();
        let mut kept_groups = 0usize;
        let mut dropped_zero_var = 0usize;
        let mut with_token_ids = 0usize;
        let mut total_tokens = 0usize;

        for (group_id, items) in groups {
            if items.is_empty() {
                continue;
            }
            let mean = items.iter().map(|it| it.reward).sum::<f64>() / items.len() as f64;
            let var = items
                .iter()
                .map(|it| {
                    let d = it.reward - mean;
                    d * d
                })
                .sum::<f64>()
                / items.len() as f64;
            let std_dev = var.sqrt();

            if opts.nonzero_variance_only && (items.len() < 2 || std_dev <= 1e-9) {
                dropped_zero_var += 1;
                continue;
            }

            let mut group_exported = 0usize;
            for item in items {
                if let Some(min_r) = opts.min_reward {
                    if item.reward < min_r {
                        continue;
                    }
                }
                if !item.token_ids.is_empty() {
                    with_token_ids += 1;
                    total_tokens += item.token_ids.len();
                }
                let advantage = if std_dev > 1e-9 {
                    (item.reward - mean) / std_dev
                } else {
                    0.0
                };
                records.push(GrpoRecord {
                    run_id: item.run.run_id,
                    group_id: group_id.clone(),
                    dataset: item.run.dataset,
                    model: item.run.model,
                    reward: item.reward,
                    group_mean_reward: mean,
                    group_std_reward: std_dev,
                    advantage,
                    token_ids: item.token_ids,
                    logprobs: item.logprobs,
                    loss_mask: item.loss_mask,
                    messages: item.messages,
                });
                group_exported += 1;
            }

            if group_exported > 0 {
                kept_groups += 1;
            }
        }

        let exact_token_id_coverage = if records.is_empty() {
            0.0
        } else {
            with_token_ids as f64 / records.len() as f64
        };

        Ok(GrpoExportSummary {
            total_candidate_runs,
            exported_records: records.len(),
            kept_groups,
            dropped_zero_variance_groups: dropped_zero_var,
            exact_token_id_coverage,
            total_tokens_exported: total_tokens,
            truncated,
            records,
        })
    }

    pub fn export_grpo_jsonl(&self, opts: &RlExportOptions) -> Result<(GrpoExportSummary, String)> {
        let summary = self.build_grpo_dataset(opts)?;
        let mut out = String::new();
        for rec in &summary.records {
            out.push_str(&serde_json::to_string(rec)?);
            out.push('\n');
        }
        Ok((summary, out))
    }

    pub fn export_rlpack(&self, opts: &RlExportOptions) -> Result<(GrpoExportSummary, Vec<u8>)> {
        let summary = self.build_grpo_dataset(opts)?;
        let bytes = encode_rlpack(&summary.records)?;
        Ok((summary, bytes))
    }

    /// Mine chosen/rejected DPO preference pairs grouped by `(dataset, task_id)`.
    /// Collects all qualifying groups first, sorts by `reward_margin` descending, then truncates to `limit`.
    pub fn mine_dpo_pairs(
        &self,
        dataset: Option<&str>,
        min_margin: f64,
        limit: u32,
    ) -> Result<Vec<DpoPair>> {
        if !min_margin.is_finite() || min_margin < 0.0 {
            return Err(RolloutError::InvalidInput(format!(
                "min_margin must be finite and >= 0.0, got {min_margin}"
            )));
        }

        let (runs, _) = self.list_runs_internal(
            &RunFilter {
                dataset: dataset.map(str::to_string),
                ..Default::default()
            },
            None,
        )?;

        let mut groups: BTreeMap<String, Vec<RunSummary>> = BTreeMap::new();
        for r in runs {
            if let (Some(tid), Some(rew)) = (&r.task_id, r.reward) {
                if rew.is_finite() {
                    let key = match &r.dataset {
                        Some(d) => format!("{d}:{tid}"),
                        None => tid.clone(),
                    };
                    groups.entry(key).or_default().push(r);
                }
            }
        }

        let mut candidates: Vec<(String, RunSummary, RunSummary, f64)> = Vec::new();
        for (group_id, mut list) in groups {
            if list.len() < 2 {
                continue;
            }
            list.sort_by(|a, b| {
                b.reward
                    .unwrap_or(0.0)
                    .partial_cmp(&a.reward.unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let chosen = list[0].clone();
            let rejected = list[list.len() - 1].clone();
            let margin = chosen.reward.unwrap_or(0.0) - rejected.reward.unwrap_or(0.0);
            if margin >= min_margin {
                candidates.push((group_id, chosen, rejected, margin));
            }
        }

        // Rank by highest reward margin BEFORE loading steps and applying limit!
        candidates.sort_by(|a, b| {
            b.3.partial_cmp(&a.3)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(limit.clamp(1, 500) as usize);

        let mut pairs = Vec::with_capacity(candidates.len());
        for (group_id, chosen, rejected, margin) in candidates {
            let (c_steps, r_steps) = {
                let conn = self.conn.lock();
                (
                    load_steps_for_run(&conn, &chosen.run_id)?,
                    load_steps_for_run(&conn, &rejected.run_id)?,
                )
            };
            let c_msgs = reconstruct_full_messages(&c_steps);
            let r_msgs = reconstruct_full_messages(&r_steps);

            let mut shared_len = 0usize;
            while shared_len < c_msgs.len()
                && shared_len < r_msgs.len()
                && c_msgs[shared_len] == r_msgs[shared_len]
            {
                shared_len += 1;
            }
            let shared_prompt = c_msgs[..shared_len].to_vec();
            let chosen_completion = c_msgs[shared_len..]
                .iter()
                .map(|m| format!("[{}] {}", m.role, m.content))
                .collect::<Vec<_>>()
                .join("\n");
            let rejected_completion = r_msgs[shared_len..]
                .iter()
                .map(|m| format!("[{}] {}", m.role, m.content))
                .collect::<Vec<_>>()
                .join("\n");

            pairs.push(DpoPair {
                group_id,
                dataset: chosen.dataset.clone(),
                chosen_run_id: chosen.run_id.clone(),
                rejected_run_id: rejected.run_id.clone(),
                chosen_reward: chosen.reward.unwrap_or(0.0),
                rejected_reward: rejected.reward.unwrap_or(0.0),
                reward_margin: margin,
                shared_prompt,
                chosen_completion,
                rejected_completion,
                chosen_token_ids: collect_all_token_ids(&c_steps),
                rejected_token_ids: collect_all_token_ids(&r_steps),
            });
        }

        Ok(pairs)
    }
}

fn collect_all_token_ids(steps: &[StepRecord]) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    for s in steps {
        if let Some(t) = &s.token_ids {
            out.extend_from_slice(t);
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn reconstruct_full_messages(steps: &[StepRecord]) -> Vec<Message> {
    if let Some(last_llm_pos) = steps.iter().rposition(|s| !s.input_messages.is_empty()) {
        let last_llm = &steps[last_llm_pos];
        let mut msgs = last_llm.input_messages.clone();
        if last_llm.output_text.is_some() || !last_llm.tool_calls.is_empty() {
            msgs.push(Message {
                role: "assistant".into(),
                content: last_llm.output_text.clone().unwrap_or_default(),
                name: None,
                tool_call_id: None,
                tool_calls: last_llm.tool_calls.clone(),
            });
        }
        msgs
    } else {
        steps
            .iter()
            .filter_map(|s| {
                if s.output_text.is_none() && s.tool_calls.is_empty() {
                    return None;
                }
                Some(Message {
                    role: s.kind.as_str().to_ascii_lowercase(),
                    content: s.output_text.clone().unwrap_or_default(),
                    name: s.tool_name.clone(),
                    tool_call_id: None,
                    tool_calls: s.tool_calls.clone(),
                })
            })
            .collect()
    }
}

fn validate_grpo_record(r: &GrpoRecord) -> Result<()> {
    if !r.reward.is_finite()
        || !r.group_mean_reward.is_finite()
        || !r.group_std_reward.is_finite()
        || !r.advantage.is_finite()
    {
        return Err(RolloutError::InvalidInput(format!(
            "grpo record {} contains non-finite reward/advantage floats",
            r.run_id
        )));
    }
    if r.token_ids.len() != r.logprobs.len() || r.token_ids.len() != r.loss_mask.len() {
        return Err(RolloutError::InvalidInput(format!(
            "grpo record {} RL tensor length mismatch: token_ids={}, logprobs={}, loss_mask={}",
            r.run_id,
            r.token_ids.len(),
            r.logprobs.len(),
            r.loss_mask.len()
        )));
    }
    Ok(())
}

pub fn encode_rlpack(records: &[GrpoRecord]) -> Result<Vec<u8>> {
    let count_u32 = u32::try_from(records.len())
        .map_err(|_| RolloutError::Codec("rlpack record count overflow".into()))?;
    let mut buf = Vec::new();
    buf.extend_from_slice(RLPACK_MAGIC);
    buf.extend_from_slice(&RLPACK_VERSION.to_le_bytes());
    buf.extend_from_slice(&count_u32.to_le_bytes());

    for r in records {
        validate_grpo_record(r)?;
        let hdr = RlPackHeader {
            run_id: r.run_id.clone(),
            group_id: r.group_id.clone(),
            dataset: r.dataset.clone(),
            model: r.model.clone(),
            reward: r.reward,
            group_mean_reward: r.group_mean_reward,
            group_std_reward: r.group_std_reward,
            advantage: r.advantage,
            messages: r.messages.clone(),
        };
        let hdr_bytes = serde_json::to_vec(&hdr)?;
        let tid_bytes = encode_token_ids(&r.token_ids)?;
        let lp_bytes = encode_logprobs(&r.logprobs)?;
        let mask_bytes = encode_loss_mask(&r.loss_mask)?;

        write_len_prefixed(&mut buf, &hdr_bytes)?;
        write_len_prefixed(&mut buf, &tid_bytes)?;
        write_len_prefixed(&mut buf, &lp_bytes)?;
        write_len_prefixed(&mut buf, &mask_bytes)?;
    }
    Ok(buf)
}

pub fn decode_rlpack(data: &[u8]) -> Result<Vec<GrpoRecord>> {
    if data.len() < 10 {
        return Err(RolloutError::Codec("rlpack buffer too short".into()));
    }
    if &data[0..4] != RLPACK_MAGIC {
        return Err(RolloutError::Codec("invalid rlpack magic header".into()));
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    if version != RLPACK_VERSION {
        return Err(RolloutError::Codec(format!(
            "unsupported rlpack version {version}"
        )));
    }
    let count = u32::from_le_bytes([data[6], data[7], data[8], data[9]]) as usize;
    let max_possible = (data.len() - 10) / RLPACK_MIN_RECORD_BYTES;
    if count > max_possible {
        return Err(RolloutError::Codec(format!(
            "rlpack claims {count} records but payload can hold at most {max_possible}"
        )));
    }

    let mut cursor = 10usize;
    let mut out = Vec::with_capacity(count.min(100_000));

    for _ in 0..count {
        let hdr_bytes = read_len_prefixed(data, &mut cursor)?;
        let tid_bytes = read_len_prefixed(data, &mut cursor)?;
        let lp_bytes = read_len_prefixed(data, &mut cursor)?;
        let mask_bytes = read_len_prefixed(data, &mut cursor)?;

        let hdr: RlPackHeader = serde_json::from_slice(hdr_bytes)?;
        let token_ids = decode_token_ids(tid_bytes)?;
        let logprobs = decode_logprobs(lp_bytes)?;
        let loss_mask = decode_loss_mask(mask_bytes)?;

        let rec = GrpoRecord {
            run_id: hdr.run_id,
            group_id: hdr.group_id,
            dataset: hdr.dataset,
            model: hdr.model,
            reward: hdr.reward,
            group_mean_reward: hdr.group_mean_reward,
            group_std_reward: hdr.group_std_reward,
            advantage: hdr.advantage,
            token_ids,
            logprobs,
            loss_mask,
            messages: hdr.messages,
        };
        validate_grpo_record(&rec)?;
        out.push(rec);
    }
    if cursor != data.len() {
        return Err(RolloutError::Codec("trailing bytes in rlpack".into()));
    }
    Ok(out)
}

fn write_len_prefixed(buf: &mut Vec<u8>, slice: &[u8]) -> Result<()> {
    let len = u32::try_from(slice.len())
        .map_err(|_| RolloutError::Codec("rlpack field exceeds u32::MAX".into()))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(slice);
    Ok(())
}

fn read_len_prefixed<'a>(data: &'a [u8], cursor: &mut usize) -> Result<&'a [u8]> {
    if *cursor + 4 > data.len() {
        return Err(RolloutError::Codec(
            "unexpected EOF reading rlpack field length".into(),
        ));
    }
    let len = u32::from_le_bytes([
        data[*cursor],
        data[*cursor + 1],
        data[*cursor + 2],
        data[*cursor + 3],
    ]) as usize;
    *cursor += 4;
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| RolloutError::Codec("rlpack field length overflow".into()))?;
    if end > data.len() {
        return Err(RolloutError::Codec(
            "unexpected EOF reading rlpack field".into(),
        ));
    }
    let slice = &data[*cursor..end];
    *cursor = end;
    Ok(slice)
}

fn parquet_props() -> WriterProperties {
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
        .build()
}

fn write_runs_parquet(runs: &[RunSummary], path: &Path) -> Result<u64> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("project", DataType::Utf8, false),
        Field::new("dataset", DataType::Utf8, true),
        Field::new("task_id", DataType::Utf8, true),
        Field::new("name", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, true),
        Field::new("status", DataType::Utf8, false),
        Field::new("reward", DataType::Float64, true),
        Field::new("parent_run_id", DataType::Utf8, true),
        Field::new("fork_step", DataType::UInt32, true),
        Field::new("step_count", DataType::UInt32, false),
        Field::new("error_count", DataType::UInt32, false),
        Field::new("total_input_tokens", DataType::UInt64, false),
        Field::new("total_output_tokens", DataType::UInt64, false),
        Field::new("total_cached_tokens", DataType::UInt64, false),
        Field::new("total_cost_usd", DataType::Float64, false),
        Field::new("total_duration_ms", DataType::UInt64, false),
        Field::new("tags_json", DataType::Utf8, true),
        Field::new("metadata_json", DataType::Utf8, true),
        Field::new("started_at", DataType::Utf8, false),
    ]));

    let tags_jsons: Vec<Option<String>> = runs
        .iter()
        .map(|r| {
            if r.tags.is_empty() {
                None
            } else {
                serde_json::to_string(&r.tags).ok()
            }
        })
        .collect();
    let meta_jsons: Vec<Option<String>> = runs
        .iter()
        .map(|r| {
            if r.metadata.is_empty() {
                None
            } else {
                serde_json::to_string(&r.metadata).ok()
            }
        })
        .collect();

    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(
            runs.iter().map(|r| r.run_id.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            runs.iter().map(|r| r.project.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            runs.iter().map(|r| r.dataset.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            runs.iter().map(|r| r.task_id.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            runs.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            runs.iter().map(|r| r.model.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            runs.iter().map(|r| r.status.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            runs.iter().map(|r| r.reward).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            runs.iter()
                .map(|r| r.parent_run_id.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            runs.iter().map(|r| r.fork_step).collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            runs.iter().map(|r| r.step_count).collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            runs.iter().map(|r| r.error_count).collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            runs.iter().map(|r| r.total_input_tokens).collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            runs.iter()
                .map(|r| r.total_output_tokens)
                .collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            runs.iter()
                .map(|r| r.total_cached_tokens)
                .collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            runs.iter().map(|r| r.total_cost_usd).collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            runs.iter().map(|r| r.total_duration_ms).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            tags_jsons.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            meta_jsons.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            runs.iter()
                .map(|r| r.started_at.to_rfc3339())
                .collect::<Vec<_>>(),
        )),
    ];

    let batch = RecordBatch::try_new(schema.clone(), cols)
        .map_err(|e| RolloutError::Codec(format!("arrow runs batch error: {e}")))?;
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, Some(parquet_props()))
        .map_err(|e| RolloutError::Codec(format!("parquet runs writer error: {e}")))?;
    writer
        .write(&batch)
        .map_err(|e| RolloutError::Codec(format!("parquet runs write error: {e}")))?;
    writer
        .close()
        .map_err(|e| RolloutError::Codec(format!("parquet runs close error: {e}")))?;
    Ok(std::fs::metadata(path)?.len())
}

fn write_steps_parquet(steps: &[StepRecord], path: &Path) -> Result<u64> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("span_id", DataType::Utf8, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("parent_span_id", DataType::Utf8, true),
        Field::new("step_index", DataType::UInt32, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, true),
        Field::new("tool_name", DataType::Utf8, true),
        Field::new("prefix_hash", DataType::Utf8, true),
        Field::new("tools_schema_hash", DataType::Utf8, true),
        Field::new("input_messages_json", DataType::Utf8, true),
        Field::new("tools_schema_json", DataType::Utf8, true),
        Field::new("input_text", DataType::Utf8, true),
        Field::new("output_text", DataType::Utf8, true),
        Field::new("tool_calls_json", DataType::Utf8, true),
        Field::new("error_message", DataType::Utf8, true),
        Field::new("input_tokens", DataType::UInt32, false),
        Field::new("output_tokens", DataType::UInt32, false),
        Field::new("cached_tokens", DataType::UInt32, false),
        Field::new("cost_usd", DataType::Float64, false),
        Field::new("duration_ms", DataType::UInt64, false),
        Field::new("token_ids_json", DataType::Utf8, true),
        Field::new("logprobs_json", DataType::Utf8, true),
        Field::new("loss_mask_json", DataType::Utf8, true),
        Field::new("metadata_json", DataType::Utf8, true),
        Field::new("started_at", DataType::Utf8, false),
    ]));

    let msg_jsons: Vec<Option<String>> = steps
        .iter()
        .map(|s| {
            if s.input_messages.is_empty() {
                None
            } else {
                serde_json::to_string(&s.input_messages).ok()
            }
        })
        .collect();
    let schema_jsons: Vec<Option<String>> = steps
        .iter()
        .map(|s| s.tools_schema.as_ref().and_then(|v| serde_json::to_string(v).ok()))
        .collect();
    let step_meta_jsons: Vec<Option<String>> = steps
        .iter()
        .map(|s| {
            if s.metadata.is_empty() {
                None
            } else {
                serde_json::to_string(&s.metadata).ok()
            }
        })
        .collect();

    let tc_jsons: Vec<Option<String>> = steps
        .iter()
        .map(|s| {
            if s.tool_calls.is_empty() {
                None
            } else {
                serde_json::to_string(&s.tool_calls).ok()
            }
        })
        .collect();
    let tid_jsons: Vec<Option<String>> = steps
        .iter()
        .map(|s| s.token_ids.as_ref().and_then(|v| serde_json::to_string(v).ok()))
        .collect();
    let lp_jsons: Vec<Option<String>> = steps
        .iter()
        .map(|s| s.logprobs.as_ref().and_then(|v| serde_json::to_string(v).ok()))
        .collect();
    let mask_jsons: Vec<Option<String>> = steps
        .iter()
        .map(|s| s.loss_mask.as_ref().and_then(|v| serde_json::to_string(v).ok()))
        .collect();

    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(
            steps.iter().map(|s| s.span_id.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps.iter().map(|s| s.run_id.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps
                .iter()
                .map(|s| s.parent_span_id.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            steps.iter().map(|s| s.step_index).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps.iter().map(|s| s.kind.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps.iter().map(|s| s.status.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps.iter().map(|s| s.model.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps
                .iter()
                .map(|s| s.tool_name.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps
                .iter()
                .map(|s| s.prefix_hash.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps
                .iter()
                .map(|s| s.tools_schema_hash.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            msg_jsons.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            schema_jsons.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps
                .iter()
                .map(|s| s.input_text.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps
                .iter()
                .map(|s| s.output_text.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            tc_jsons.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps
                .iter()
                .map(|s| s.error_message.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            steps.iter().map(|s| s.input_tokens).collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            steps.iter().map(|s| s.output_tokens).collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            steps.iter().map(|s| s.cached_tokens).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            steps.iter().map(|s| s.cost_usd).collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            steps.iter().map(|s| s.duration_ms).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            tid_jsons.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            lp_jsons.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            mask_jsons.iter().map(|o| o.as_deref()).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            step_meta_jsons
                .iter()
                .map(|o| o.as_deref())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            steps
                .iter()
                .map(|s| s.started_at.to_rfc3339())
                .collect::<Vec<_>>(),
        )),
    ];

    let batch = RecordBatch::try_new(schema.clone(), cols)
        .map_err(|e| RolloutError::Codec(format!("arrow steps batch error: {e}")))?;
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, Some(parquet_props()))
        .map_err(|e| RolloutError::Codec(format!("parquet steps writer error: {e}")))?;
    writer
        .write(&batch)
        .map_err(|e| RolloutError::Codec(format!("parquet steps write error: {e}")))?;
    writer
        .close()
        .map_err(|e| RolloutError::Codec(format!("parquet steps close error: {e}")))?;
    Ok(std::fs::metadata(path)?.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{IngestRunRequest, RunStatus, StepInput, StepKind};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::tempdir;

    fn mk_run(
        id: &str,
        task: &str,
        reward: f64,
        reply: &str,
        tids: Option<Vec<u32>>,
    ) -> IngestRunRequest {
        let len = tids.as_ref().map(|v| v.len());
        IngestRunRequest {
            run_id: Some(id.into()),
            project: "rl".into(),
            dataset: Some("swe_rl".into()),
            task_id: Some(task.into()),
            name: Some(id.into()),
            model: Some("qwen3-8b".into()),
            status: Some(if reward > 0.5 {
                RunStatus::Ok
            } else {
                RunStatus::Error
            }),
            reward: Some(reward),
            parent_run_id: None,
            fork_step: None,
            tags: BTreeMap::new(),
            metadata: BTreeMap::new(),
            started_at: None,
            steps: vec![StepInput {
                span_id: None,
                parent_span_id: None,
                step_index: 0,
                kind: StepKind::Llm,
                name: "llm_0".into(),
                status: RunStatus::Ok,
                model: Some("qwen3-8b".into()),
                tool_name: None,
                input_messages: vec![Message {
                    role: "user".into(),
                    content: format!("Solve {task}"),
                    name: None,
                    tool_call_id: None,
                    tool_calls: vec![],
                }],
                tools_schema: None,
                input_text: None,
                output_text: Some(reply.into()),
                tool_calls: vec![],
                error_message: None,
                input_tokens: 100,
                output_tokens: 50,
                cached_tokens: 0,
                cost_usd: 0.001,
                duration_ms: 120,
                started_at: None,
                token_ids: tids,
                logprobs: len.map(|l| vec![-0.1; l]),
                loss_mask: len.map(|l| vec![true; l]),
                metadata: BTreeMap::new(),
            }],
        }
    }

    #[test]
    fn grpo_variance_filter_rlpack_dpo_and_parquet_export() {
        let store = RolloutStore::open_in_memory().unwrap();
        store
            .ingest_runs_batch(vec![
                // task_var: real variance among token-bearing runs -> KEPT
                mk_run("r1", "task_var", 1.0, "correct patch", Some(vec![10, 20, 30])),
                mk_run("r2", "task_var", 0.0, "broken patch", Some(vec![10, 99, 100])),
                // task_flat: zero variance among token-bearing runs even though missing-token run has 0.0 -> DROPPED!
                mk_run("r3", "task_flat", 1.0, "ok 1", Some(vec![5, 6])),
                mk_run("r4", "task_flat", 1.0, "ok 2", Some(vec![5, 7])),
                mk_run("r5", "task_flat", 0.0, "no tids fail", None),
                // task_z_high_margin: alphabetically last, highest margin (2.0) -> must rank #1 in DPO limit=1!
                mk_run("r6", "task_z_high", 2.0, "best", Some(vec![1, 2])),
                mk_run("r7", "task_z_high", 0.0, "worst", Some(vec![1, 3])),
            ])
            .unwrap();

        let (summary, rlpack_bytes) = store
            .export_rlpack(&RlExportOptions {
                dataset: Some("swe_rl".into()),
                nonzero_variance_only: true,
                require_token_ids: true,
                ..Default::default()
            })
            .unwrap();

        assert_eq!(summary.kept_groups, 2); // task_var + task_z_high
        assert_eq!(summary.dropped_zero_variance_groups, 1); // task_flat properly dropped!
        assert_eq!(summary.exported_records, 4);
        assert_eq!(summary.exact_token_id_coverage, 1.0);

        // Bit-exact rlpack round-trip INCLUDING group_mean_reward & group_std_reward
        let decoded = decode_rlpack(&rlpack_bytes).unwrap();
        assert_eq!(decoded.len(), 4);
        assert_eq!(decoded[0].token_ids, summary.records[0].token_ids);
        assert_eq!(decoded[0].group_mean_reward, summary.records[0].group_mean_reward);
        assert_eq!(decoded[0].group_std_reward, summary.records[0].group_std_reward);

        // Adversarial 10-byte OOM bomb rejected immediately
        let oom_bomb = b"RLPK\x01\x00\xFF\xFF\xFF\xFF";
        assert!(decode_rlpack(oom_bomb).is_err());

        // DPO pair mining: limit=1 returns highest-margin pair (task_z_high, margin=2.0), NOT alphabetical first!
        assert!(store.mine_dpo_pairs(None, f64::NAN, 10).is_err());
        assert!(store.mine_dpo_pairs(None, -0.5, 10).is_err());
        let top1 = store.mine_dpo_pairs(Some("swe_rl"), 0.5, 1).unwrap();
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].chosen_run_id, "r6");
        assert_eq!(top1[0].reward_margin, 2.0);

        // Real Apache Parquet readability check for BOTH runs.parquet AND steps.parquet!
        let dir = tempdir().unwrap();
        let runs_pq = dir.path().join("runs.parquet");
        let steps_pq = dir.path().join("steps.parquet");
        let stats = store
            .export_parquet(&RunFilter::default(), &runs_pq, &steps_pq)
            .unwrap();
        assert_eq!(stats.runs_exported, 7);
        assert_eq!(stats.steps_exported, 7);

        let r_reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&runs_pq).unwrap())
            .unwrap()
            .build()
            .unwrap();
        assert_eq!(r_reader.map(|b| b.unwrap().num_rows()).sum::<usize>(), 7);

        let s_builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&steps_pq).unwrap()).unwrap();
        let s_schema = s_builder.schema().clone();
        assert_eq!(
            s_schema.field_with_name("duration_ms").unwrap().data_type(),
            &DataType::UInt64
        );
        assert!(s_schema.field_with_name("logprobs_json").is_ok());
        assert!(s_schema.field_with_name("loss_mask_json").is_ok());
        let s_rows: usize = s_builder.build().unwrap().map(|b| b.unwrap().num_rows()).sum();
        assert_eq!(s_rows, 7);
    }
}
