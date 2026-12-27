//! BLAKE3 Merkle-DAG content-addressed prefix block store & compression.
//!
//! Each message in an LLM turn is canonically serialized, hashed with BLAKE3,
//! and chained with its predecessor (`prefix_hash = blake3(prev || msg_hash)`).
//! Tools schemas are also stored content-addressed so cache-bust forensics can
//! distinguish `tool_schema_reordered` from `tool_schema_changed`, and `FORK`
//! can reconstruct the exact request payload.

use crate::error::{Result, RolloutError};
use crate::models::Message;
use serde_json::Value;

pub const ZSTD_LEVEL: i32 = 3;
pub const MAX_BLOCK_RAW_BYTES: usize = 64 * 1024 * 1024; // 64 MiB safety cap
pub const TOOLS_SCHEMA_ROLE: &str = "__tools_schema__";

#[derive(Debug, Clone)]
pub struct PendingPrefixBlock {
    pub block_hash: String,
    pub role: String,
    pub raw_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct MerklePrefixPlan {
    /// Cumulative prefix hash after the last message in this turn.
    pub cumulative_prefix_hash: Option<String>,
    /// Per-message content hashes (in order) for this turn.
    pub block_hashes: Vec<String>,
    /// Cumulative prefix hash at EACH message boundary (used for exact cache-bust offset).
    pub prefix_chain: Vec<String>,
    /// Blocks (messages + optional tools_schema) ready for lazy compression & dedup upsert.
    pub pending_blocks: Vec<PendingPrefixBlock>,
    /// Raw uncompressed byte count of all input messages for this turn.
    pub total_raw_bytes: usize,
    /// Optional canonical hash of the tools schema sent on this turn.
    pub tools_schema_hash: Option<String>,
}

/// Produce deterministic JSON bytes with recursively sorted object keys so two
/// semantically identical schemas/arguments always hash identically.
pub fn canonical_json_bytes(value: &Value) -> Result<Vec<u8>> {
    let normalized = sort_json_value(value);
    Ok(serde_json::to_vec(&normalized)?)
}

fn sort_json_value(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = serde_json::Map::with_capacity(entries.len());
            for (k, val) in entries {
                out.insert(k.clone(), sort_json_value(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}

pub fn hash_value_canonical(value: &Value) -> Result<String> {
    let bytes = canonical_json_bytes(value)?;
    Ok(hex::encode(blake3::hash(&bytes).as_bytes()))
}

pub fn compress_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() > MAX_BLOCK_RAW_BYTES {
        return Err(RolloutError::Codec(format!(
            "block raw_bytes {} exceeds limit {MAX_BLOCK_RAW_BYTES}",
            raw.len()
        )));
    }
    zstd::bulk::compress(raw, ZSTD_LEVEL)
        .map_err(|e| RolloutError::Codec(format!("zstd compress failed: {e}")))
}

pub fn decompress_bytes(compressed: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
    if expected_raw_len > MAX_BLOCK_RAW_BYTES {
        return Err(RolloutError::Codec(format!(
            "expected raw_bytes {expected_raw_len} exceeds safety limit {MAX_BLOCK_RAW_BYTES}"
        )));
    }
    let cap = expected_raw_len.max(64);
    let out = zstd::bulk::decompress(compressed, cap)
        .map_err(|e| RolloutError::Codec(format!("zstd decompress failed: {e}")))?;
    if out.len() != expected_raw_len {
        return Err(RolloutError::Codec(format!(
            "zstd decompressed length mismatch: expected {expected_raw_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

/// Build the Merkle prefix chain and pending content-addressed blocks for a turn.
/// Compression is intentionally deferred so the store skips zstd for blocks that
/// already exist in `prefix_blocks` (eliminating O(N^2) re-compression).
pub fn plan_merkle_prefix(
    messages: &[Message],
    tools_schema: Option<&Value>,
) -> Result<MerklePrefixPlan> {
    let mut pending_blocks = Vec::with_capacity(messages.len() + usize::from(tools_schema.is_some()));

    let tools_schema_hash = match tools_schema {
        Some(schema_val) => {
            let raw = canonical_json_bytes(schema_val)?;
            let hash = hex::encode(blake3::hash(&raw).as_bytes());
            pending_blocks.push(PendingPrefixBlock {
                block_hash: hash.clone(),
                role: TOOLS_SCHEMA_ROLE.to_string(),
                raw_bytes: raw,
            });
            Some(hash)
        }
        None => None,
    };

    let mut block_hashes = Vec::with_capacity(messages.len());
    let mut prefix_chain = Vec::with_capacity(messages.len());
    let mut total_raw_bytes = 0usize;

    // Seed the chain with the tools schema hash (if present) so tool-schema mutations
    // naturally show up at position 0 of the prefix Merkle chain.
    let mut rolling_hash: [u8; 32] = match &tools_schema_hash {
        Some(h) => *blake3::hash(format!("tools:{h}").as_bytes()).as_bytes(),
        None => [0u8; 32],
    };

    for msg in messages {
        let msg_val = serde_json::to_value(msg)?;
        let raw = canonical_json_bytes(&msg_val)?;
        let msg_hash_bytes = *blake3::hash(&raw).as_bytes();
        let block_hash = hex::encode(msg_hash_bytes);

        let mut hasher = blake3::Hasher::new();
        hasher.update(&rolling_hash);
        hasher.update(&msg_hash_bytes);
        rolling_hash = *hasher.finalize().as_bytes();

        total_raw_bytes = total_raw_bytes
            .checked_add(raw.len())
            .ok_or_else(|| RolloutError::Codec("total_raw_bytes overflow".into()))?;
        block_hashes.push(block_hash.clone());
        prefix_chain.push(hex::encode(rolling_hash));
        pending_blocks.push(PendingPrefixBlock {
            block_hash,
            role: msg.role.clone(),
            raw_bytes: raw,
        });
    }

    let cumulative_prefix_hash = prefix_chain.last().cloned();

    Ok(MerklePrefixPlan {
        cumulative_prefix_hash,
        block_hashes,
        prefix_chain,
        pending_blocks,
        total_raw_bytes,
        tools_schema_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prefix_chain_shares_blocks_and_detects_mutation() {
        let sys = Message {
            role: "system".into(),
            content: "You are a helpful coding agent with 12 tools.".repeat(20),
            name: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let u1 = Message {
            role: "user".into(),
            content: "Fix failing test in auth.rs".into(),
            name: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let a1 = Message {
            role: "assistant".into(),
            content: "Reading auth.rs".into(),
            name: None,
            tool_call_id: None,
            tool_calls: vec![],
        };

        let turn1 = plan_merkle_prefix(&[sys.clone(), u1.clone()], None).unwrap();
        let turn2 = plan_merkle_prefix(&[sys.clone(), u1.clone(), a1.clone()], None).unwrap();

        assert_eq!(turn1.prefix_chain[0], turn2.prefix_chain[0]);
        assert_eq!(turn1.prefix_chain[1], turn2.prefix_chain[1]);
        assert_eq!(turn1.block_hashes[0], turn2.block_hashes[0]);

        let mut sys_busted = sys.clone();
        sys_busted.content.push_str(" timestamp=123456");
        let turn2_busted = plan_merkle_prefix(&[sys_busted, u1, a1], None).unwrap();
        assert_ne!(turn1.prefix_chain[0], turn2_busted.prefix_chain[0]);
    }

    #[test]
    fn tools_schema_is_key_order_invariant_but_array_order_sensitive() {
        let s1 = json!([
            {"name": "bash", "params": {"cmd": "string", "timeout": "int"}},
            {"name": "read_file", "params": {"path": "string"}}
        ]);
        let s2 = json!([
            {"params": {"timeout": "int", "cmd": "string"}, "name": "bash"},
            {"params": {"path": "string"}, "name": "read_file"}
        ]);
        let s_reordered = json!([
            {"name": "read_file", "params": {"path": "string"}},
            {"name": "bash", "params": {"cmd": "string", "timeout": "int"}}
        ]);

        assert_eq!(
            hash_value_canonical(&s1).unwrap(),
            hash_value_canonical(&s2).unwrap()
        );
        // Reordering tool definitions busts real LLM prompt caches, so hashes MUST differ!
        assert_ne!(
            hash_value_canonical(&s1).unwrap(),
            hash_value_canonical(&s_reordered).unwrap()
        );
    }

    #[test]
    fn empty_and_duplicate_messages_and_decompress_errors() {
        let empty = plan_merkle_prefix(&[], None).unwrap();
        assert!(empty.cumulative_prefix_hash.is_none());
        assert!(empty.block_hashes.is_empty());

        let dup_msg = Message {
            role: "user".into(),
            content: "retry".into(),
            name: None,
            tool_call_id: None,
            tool_calls: vec![],
        };
        let dup_plan = plan_merkle_prefix(&[dup_msg.clone(), dup_msg], None).unwrap();
        assert_eq!(dup_plan.block_hashes[0], dup_plan.block_hashes[1]);
        // Cumulative prefix chain differs even when content hashes repeat!
        assert_ne!(dup_plan.prefix_chain[0], dup_plan.prefix_chain[1]);

        let raw = b"hello rolloutdb";
        let comp = compress_bytes(raw).unwrap();
        assert_eq!(decompress_bytes(&comp, raw.len()).unwrap(), raw);
        // Mismatched expected length must fail
        assert!(decompress_bytes(&comp, raw.len() + 1).is_err());
        // Corrupt bytes must fail
        assert!(decompress_bytes(b"not-a-zstd-frame", 10).is_err());
        // Safety cap exceeded must fail without allocating
        assert!(decompress_bytes(&comp, MAX_BLOCK_RAW_BYTES + 1).is_err());
    }
}
