//! Bit-exact compact binary codecs for RL trajectory tensors:
//! - `token_ids`: ZigZag + LEB128 delta encoding for `Vec<u32>` (0% retokenization drift)
//! - `logprobs`: IEEE-754 binary16 (`half::f16`) little-endian packed buffer
//! - `loss_mask`: Length-prefixed compact bitset (1 bit per token)

use crate::error::{Result, RolloutError};
use half::f16;

pub const MAX_TOKEN_SEQUENCE_LEN: usize = 10_000_000;
pub const F16_MAX_FINITE: f32 = 65_504.0;

fn write_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn read_varint(data: &[u8], cursor: &mut usize) -> Result<u64> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        if *cursor >= data.len() {
            return Err(RolloutError::Codec("unexpected EOF reading varint".into()));
        }
        let byte = data[*cursor];
        *cursor += 1;
        // On the 10th byte (shift == 63), only 0x00 or 0x01 is valid (no continuation bit, bit 0 only).
        if shift >= 64 || (shift == 63 && byte > 1) {
            return Err(RolloutError::Codec("varint overflow".into()));
        }
        result |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

#[inline]
fn zigzag_encode(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn zigzag_decode(v: u64) -> i64 {
    ((v >> 1) as i64) ^ (-((v & 1) as i64))
}

/// Encode `token_ids` using length prefix + ZigZag delta varints.
pub fn encode_token_ids(tokens: &[u32]) -> Result<Vec<u8>> {
    if tokens.len() > MAX_TOKEN_SEQUENCE_LEN {
        return Err(RolloutError::InvalidInput(format!(
            "token_ids length {} exceeds max {MAX_TOKEN_SEQUENCE_LEN}",
            tokens.len()
        )));
    }
    let mut out = Vec::with_capacity(tokens.len() * 2 + 4);
    write_varint(&mut out, tokens.len() as u64);
    let mut prev: i64 = 0;
    for &t in tokens {
        let cur = t as i64;
        let delta = cur - prev;
        write_varint(&mut out, zigzag_encode(delta));
        prev = cur;
    }
    Ok(out)
}

/// Decode `token_ids` bit-for-bit back into `Vec<u32>`.
pub fn decode_token_ids(data: &[u8]) -> Result<Vec<u32>> {
    let mut cursor = 0;
    let raw_len = read_varint(data, &mut cursor)?;
    if raw_len > MAX_TOKEN_SEQUENCE_LEN as u64 {
        return Err(RolloutError::Codec(format!(
            "token_ids length too large: {raw_len}"
        )));
    }
    let len = usize::try_from(raw_len)
        .map_err(|_| RolloutError::Codec(format!("token_ids length overflow: {raw_len}")))?;
    // Each encoded delta occupies at least 1 byte; prevent OOM allocation on short/malicious input.
    let remaining = data.len().saturating_sub(cursor);
    if len > remaining {
        return Err(RolloutError::Codec(format!(
            "token_ids claims {len} elements but only {remaining} bytes remain"
        )));
    }

    let mut out = Vec::with_capacity(len);
    let mut prev: i64 = 0;
    for _ in 0..len {
        let zz = read_varint(data, &mut cursor)?;
        let delta = zigzag_decode(zz);
        let cur = prev
            .checked_add(delta)
            .ok_or_else(|| RolloutError::Codec("token_id delta overflow".into()))?;
        if cur < 0 || cur > u32::MAX as i64 {
            return Err(RolloutError::Codec(format!(
                "token_id out of u32 range: {cur}"
            )));
        }
        out.push(cur as u32);
        prev = cur;
    }
    if cursor != data.len() {
        return Err(RolloutError::Codec(
            "trailing bytes in encoded token_ids".into(),
        ));
    }
    Ok(out)
}

/// Encode logprobs as IEEE-754 `f16` (2 bytes/token, 50% size of `f32`).
/// Rejects NaN, Inf, and values outside finite `f16` range `[-65504.0, 65504.0]`.
pub fn encode_logprobs(logprobs: &[f32]) -> Result<Vec<u8>> {
    if logprobs.len() > MAX_TOKEN_SEQUENCE_LEN {
        return Err(RolloutError::InvalidInput(format!(
            "logprobs length {} exceeds max {MAX_TOKEN_SEQUENCE_LEN}",
            logprobs.len()
        )));
    }
    let len_u32 = u32::try_from(logprobs.len())
        .map_err(|_| RolloutError::InvalidInput("logprobs length exceeds u32::MAX".into()))?;
    let mut out = Vec::with_capacity(4 + logprobs.len() * 2);
    out.extend_from_slice(&len_u32.to_le_bytes());
    for (idx, &lp) in logprobs.iter().enumerate() {
        if !lp.is_finite() || lp.abs() > F16_MAX_FINITE {
            return Err(RolloutError::InvalidInput(format!(
                "logprob at index {idx} is non-finite or out of f16 range: {lp}"
            )));
        }
        let h = f16::from_f32(lp);
        if !h.is_finite() {
            return Err(RolloutError::InvalidInput(format!(
                "logprob at index {idx} overflowed f16: {lp}"
            )));
        }
        out.extend_from_slice(&h.to_le_bytes());
    }
    Ok(out)
}

/// Decode `f16`-packed logprobs back to `Vec<f32>`.
pub fn decode_logprobs(data: &[u8]) -> Result<Vec<f32>> {
    if data.len() < 4 {
        return Err(RolloutError::Codec("logprobs buffer too short".into()));
    }
    let len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if len > MAX_TOKEN_SEQUENCE_LEN {
        return Err(RolloutError::Codec(format!(
            "logprobs length too large: {len}"
        )));
    }
    let expected = 4usize
        .checked_add(
            len.checked_mul(2)
                .ok_or_else(|| RolloutError::Codec("logprobs length overflow".into()))?,
        )
        .ok_or_else(|| RolloutError::Codec("logprobs size overflow".into()))?;
    if data.len() != expected {
        return Err(RolloutError::Codec(format!(
            "logprobs length mismatch: expected {expected} bytes, got {}",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let off = 4 + i * 2;
        let h = f16::from_le_bytes([data[off], data[off + 1]]);
        if !h.is_finite() {
            return Err(RolloutError::Codec(format!(
                "corrupt non-finite f16 logprob at index {i}"
            )));
        }
        out.push(h.to_f32());
    }
    Ok(out)
}

/// Encode `loss_mask` (`Vec<bool>`) as 4-byte length + packed bitset.
pub fn encode_loss_mask(mask: &[bool]) -> Result<Vec<u8>> {
    if mask.len() > MAX_TOKEN_SEQUENCE_LEN {
        return Err(RolloutError::InvalidInput(format!(
            "loss_mask length {} exceeds max {MAX_TOKEN_SEQUENCE_LEN}",
            mask.len()
        )));
    }
    let len_u32 = u32::try_from(mask.len())
        .map_err(|_| RolloutError::InvalidInput("loss_mask length exceeds u32::MAX".into()))?;
    let byte_len = mask.len().div_ceil(8);
    let mut out = vec![0u8; 4 + byte_len];
    out[..4].copy_from_slice(&len_u32.to_le_bytes());
    for (i, &bit) in mask.iter().enumerate() {
        if bit {
            out[4 + (i / 8)] |= 1u8 << (i % 8);
        }
    }
    Ok(out)
}

/// Decode compact bitset back into exact `Vec<bool>`.
/// Rejects non-canonical trailing padding bits in the final byte.
pub fn decode_loss_mask(data: &[u8]) -> Result<Vec<bool>> {
    if data.len() < 4 {
        return Err(RolloutError::Codec("loss_mask buffer too short".into()));
    }
    let len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if len > MAX_TOKEN_SEQUENCE_LEN {
        return Err(RolloutError::Codec(format!(
            "loss_mask length too large: {len}"
        )));
    }
    let byte_len = len.div_ceil(8);
    if data.len() != 4 + byte_len {
        return Err(RolloutError::Codec(format!(
            "loss_mask size mismatch: expected {} bytes, got {}",
            4 + byte_len,
            data.len()
        )));
    }
    let rem_bits = len % 8;
    if rem_bits != 0 {
        let last = data[4 + byte_len - 1];
        let unused_mask = !((1u8 << rem_bits) - 1);
        if (last & unused_mask) != 0 {
            return Err(RolloutError::Codec(
                "non-zero unused padding bits in loss_mask".into(),
            ));
        }
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push(((data[4 + (i / 8)] >> (i % 8)) & 1) == 1);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_ids_round_trip_edge_cases() {
        let cases = vec![
            vec![],
            vec![0],
            vec![1, 2, 3, 4, 5],
            vec![128000, 9906, 11, 264, 151643, 0, u32::MAX, 42, 42, 41],
        ];
        for case in cases {
            let enc = encode_token_ids(&case).unwrap();
            let dec = decode_token_ids(&enc).unwrap();
            assert_eq!(case, dec);
        }
    }

    #[test]
    fn token_ids_randomized_property_round_trip() {
        let mut seed: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut tokens = Vec::with_capacity(4096);
        for _ in 0..4096 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            tokens.push((seed >> 32) as u32 % 200_000);
        }
        let enc = encode_token_ids(&tokens).unwrap();
        let dec = decode_token_ids(&enc).unwrap();
        assert_eq!(tokens, dec);
    }

    #[test]
    fn token_ids_rejects_oom_dos_and_corrupt_inputs() {
        // 4-byte payload claiming 10_000_000 tokens must fail immediately without allocating 40MB
        let mut malicious = Vec::new();
        write_varint(&mut malicious, 10_000_000);
        assert!(decode_token_ids(&malicious).is_err());

        // Empty buffer
        assert!(decode_token_ids(&[]).is_err());

        // 10-byte varint with continuation bit set on 10th byte -> varint overflow
        let overflow_10th = [0x80u8, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x81];
        let err = decode_token_ids(&overflow_10th).unwrap_err().to_string();
        assert!(err.contains("overflow"), "unexpected err: {err}");

        // Trailing bytes
        let mut enc = encode_token_ids(&[1, 2, 3]).unwrap();
        enc.push(0x00);
        assert!(decode_token_ids(&enc).is_err());

        // Delta underflow (< 0): length = 1, delta = -1 (zigzag = 1)
        let underflow = [1u8, 1u8];
        assert!(decode_token_ids(&underflow).is_err());

        // Delta overflow (> u32::MAX): length = 1, delta = u32::MAX + 1
        let mut over = Vec::new();
        write_varint(&mut over, 1);
        write_varint(&mut over, zigzag_encode((u32::MAX as i64) + 1));
        assert!(decode_token_ids(&over).is_err());
    }

    #[test]
    fn logprobs_round_trip_and_rejects_non_finite() {
        assert_eq!(decode_logprobs(&encode_logprobs(&[]).unwrap()).unwrap(), Vec::<f32>::new());

        let src = vec![-0.0012f32, -1.5, -12.25, 0.0, -0.05];
        let enc = encode_logprobs(&src).unwrap();
        assert_eq!(enc.len(), 4 + src.len() * 2);
        let dec = decode_logprobs(&enc).unwrap();
        for (a, b) in src.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 0.01, "expected {a}, got {b}");
        }

        assert!(encode_logprobs(&[f32::NAN]).is_err());
        assert!(encode_logprobs(&[f32::NEG_INFINITY]).is_err());
        assert!(encode_logprobs(&[-70_000.0]).is_err());
        assert!(decode_logprobs(&[1, 2]).is_err());
    }

    #[test]
    fn loss_mask_round_trip_and_padding_check() {
        for n in [0usize, 1, 7, 8, 9, 13, 65] {
            let mask: Vec<bool> = (0..n).map(|i| i % 3 == 0 || i == n.saturating_sub(1)).collect();
            let enc = encode_loss_mask(&mask).unwrap();
            let dec = decode_loss_mask(&enc).unwrap();
            assert_eq!(mask, dec);
        }

        // Corrupt padding bit on length=3 mask
        let mut enc = encode_loss_mask(&[true, false, true]).unwrap();
        enc[4] |= 0b1000_0000;
        assert!(decode_loss_mask(&enc).is_err());
    }
}
