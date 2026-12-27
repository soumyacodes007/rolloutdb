//! High-precision, zero-false-positive on-ingest Secret & PII Redactor for RolloutDB.
//!
//! Security & correctness guarantees:
//! - Monotonic `RedactMode` ordering (`Off < Audit < Redact`): server policy acts as a floor.
//! - Consistent per-run deterministic placeholder tokens (`<SECRET:OPENAI_KEY_1>`, `<PII:EMAIL_1>`)
//!   keyed via an ephemeral process-random BLAKE3 key so ZERO raw secrets are retained even in memory!
//! - Key-aware JSON object & map scrubbing (`{"aws_secret_access_key": "..."}`, `{"password": "..."}`,
//!   `{"pan": "..."}`, etc.) plus object key scrubbing.
//! - O(log K) interval overlap detection via `BTreeMap` (immune to O(K²) DoS on large payloads).
//! - 22+ high-precision detectors with Luhn credit-card check, Shannon entropy gating,
//!   git-SHA/UUID/asset-filename exclusions.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RedactMode {
    Off = 0,
    #[default]
    Audit = 1,
    Redact = 2,
}

impl RedactMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            RedactMode::Off => "off",
            RedactMode::Audit => "audit",
            RedactMode::Redact => "redact",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Some(RedactMode::Off),
            "audit" | "detect" | "log" => Some(RedactMode::Audit),
            "redact" | "scrub" | "mask" | "on" | "true" => Some(RedactMode::Redact),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum FindingCategory {
    Secret,
    Pii,
}

impl FindingCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            FindingCategory::Secret => "SECRET",
            FindingCategory::Pii => "PII",
        }
    }
}

/// Safe audit summary of a detected rule — intentionally NEVER includes raw secret text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionFinding {
    pub rule_name: String,
    pub category: FindingCategory,
    pub count: usize,
}

struct RuleDef {
    name: &'static str,
    category: FindingCategory,
    regex: Regex,
    group: usize,
    validator: fn(&str) -> bool,
}

fn always_valid(_: &str) -> bool {
    true
}

fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    let bytes = s.as_bytes();
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let len = bytes.len() as f64;
    let mut ent = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / len;
            ent -= p * p.log2();
        }
    }
    ent
}

fn is_pure_hex(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_uuid_like(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    parts.len() == 5
        && parts[0].len() == 8
        && parts[1].len() == 4
        && parts[2].len() == 4
        && parts[3].len() == 4
        && parts[4].len() == 12
        && parts.iter().all(|p| is_pure_hex(p))
}

fn is_placeholder(s: &str) -> bool {
    s.starts_with("<SECRET:") || s.starts_with("<PII:")
}

fn is_high_entropy_secret(s: &str) -> bool {
    if s.len() < 16 || is_placeholder(s) || is_uuid_like(s) {
        return false;
    }
    if (s.len() == 40 || s.len() == 64)
        && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return false;
    }
    let has_digit = s.bytes().any(|b| b.is_ascii_digit());
    let has_alpha = s.bytes().any(|b| b.is_ascii_alphabetic());
    has_digit && has_alpha && shannon_entropy(s) >= 3.4
}

fn is_bearer_secret(s: &str) -> bool {
    if s.len() < 20 || is_placeholder(s) || is_uuid_like(s) {
        return false;
    }
    // Allow 40/64-char hex tokens immediately after `Bearer ` (e.g. `openssl rand -hex 32`)
    shannon_entropy(s) >= 3.2
}

fn is_openai_key(s: &str) -> bool {
    // Reject plain lowercase English slugs like `sk-deployment-configuration-service`
    let tail = s
        .strip_prefix("sk-proj-")
        .or_else(|| s.strip_prefix("sk-svcacct-"))
        .or_else(|| s.strip_prefix("sk-admin-"))
        .or_else(|| s.strip_prefix("sk-"))
        .unwrap_or(s);
    if tail.len() < 20 {
        return false;
    }
    let has_digit = tail.bytes().any(|b| b.is_ascii_digit());
    let has_upper = tail.bytes().any(|b| b.is_ascii_uppercase());
    (has_digit || has_upper) && shannon_entropy(tail) >= 3.2
}

const NON_EMAIL_EXTENSIONS: &[&str] = &[
    ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
    ".json", ".yaml", ".yml", ".toml", ".css", ".html", ".xml", ".sql", ".txt", ".log", ".md",
    ".go", ".java", ".rb", ".cpp", ".hpp", ".lock", ".pdf", ".zip", ".gz", ".tar", ".wasm",
];

fn is_real_email(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    !NON_EMAIL_EXTENSIONS.iter().any(|ext| lower.ends_with(ext))
}

fn is_valid_luhn_card(raw: &str) -> bool {
    let digits: Vec<u32> = raw.chars().filter_map(|c| c.to_digit(10)).collect();
    if digits.len() < 13 || digits.len() > 19 {
        return false;
    }
    if digits.iter().all(|&d| d == digits[0]) {
        return false;
    }
    let first = digits[0];
    let first2 = digits[0] * 10 + digits[1];
    let valid_iin = first == 4
        || (51..=55).contains(&first2)
        || (22..=27).contains(&first2)
        || first2 == 34
        || first2 == 37
        || first2 == 65
        || (digits.len() >= 4
            && digits[0] == 6
            && digits[1] == 0
            && digits[2] == 1
            && digits[3] == 1);
    if !valid_iin {
        return false;
    }
    let mut sum = 0u32;
    let mut double = false;
    for &d in digits.iter().rev() {
        let mut v = d;
        if double {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        double = !double;
    }
    sum % 10 == 0
}

fn is_valid_ssn(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 3 {
        return false;
    }
    let area: u32 = parts[0].parse().unwrap_or(0);
    let group: u32 = parts[1].parse().unwrap_or(0);
    let serial: u32 = parts[2].parse().unwrap_or(0);
    area != 0 && area != 666 && area < 900 && group != 0 && serial != 0
}

fn rules() -> &'static [RuleDef] {
    static RULES: OnceLock<Vec<RuleDef>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            RuleDef {
                name: "PEM_PRIVATE_KEY",
                category: FindingCategory::Secret,
                // Disallow `-` inside body so an unclosed BEGIN header can never swallow a real key later
                regex: Regex::new(
                    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----[^-]+-----END (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----",
                )
                .unwrap(),
                group: 0,
                validator: |s| s.len() <= 32_768,
            },
            RuleDef {
                name: "DB_URL_SECRET",
                category: FindingCategory::Secret,
                regex: Regex::new(
                    r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@]+:([^@\s/]{6,})@[^\s/]+",
                )
                .unwrap(),
                group: 1,
                validator: |s| !is_placeholder(s),
            },
            RuleDef {
                name: "AWS_ACCESS_KEY",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b").unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "AWS_SECRET_KEY",
                category: FindingCategory::Secret,
                regex: Regex::new(
                    r#"(?i:\b(?:aws_secret_access_key|secret_access_key))['"]?\s*[:=]\s*['"]?([A-Za-z0-9/+=]{40})['"]?"#,
                )
                .unwrap(),
                group: 1,
                validator: |s| !is_placeholder(s),
            },
            RuleDef {
                name: "GITHUB_TOKEN",
                category: FindingCategory::Secret,
                regex: Regex::new(
                    r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{30,})\b",
                )
                .unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "ANTHROPIC_KEY",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\bsk-ant-(?:api\d{2}-)?[A-Za-z0-9_-]{20,}\b").unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "OPENROUTER_KEY",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\bsk-or-v1-[0-9a-fA-F]{32,}\b").unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "OPENAI_KEY",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}\b").unwrap(),
                group: 0,
                validator: is_openai_key,
            },
            RuleDef {
                name: "HF_TOKEN",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\bhf_[A-Za-z0-9]{24,}\b").unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "GCP_API_KEY",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\bAIza[0-9A-Za-z_-]{35,45}\b").unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "STRIPE_KEY",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b").unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "RAZORPAY_KEY",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\brzp_(?:live|test)_[A-Za-z0-9]{14,}\b").unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "SLACK_TOKEN",
                category: FindingCategory::Secret,
                regex: Regex::new(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b").unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "JWT",
                category: FindingCategory::Secret,
                regex: Regex::new(
                    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{10,}\b",
                )
                .unwrap(),
                group: 0,
                validator: always_valid,
            },
            RuleDef {
                name: "BEARER_TOKEN",
                category: FindingCategory::Secret,
                regex: Regex::new(r"(?i:\bBearer)\s+([A-Za-z0-9._~+/=-]{20,})\b").unwrap(),
                group: 1,
                validator: is_bearer_secret,
            },
            RuleDef {
                name: "HIGH_ENTROPY_SECRET",
                category: FindingCategory::Secret,
                regex: Regex::new(
                    r#"(?i:\b(?:api_?key|secret_?key|access_?token|auth_?token|client_?secret|password|passwd|private_?key))['"]?\s*[:=]\s*['"]?([A-Za-z0-9+/=_-]{16,})['"]?"#,
                )
                .unwrap(),
                group: 1,
                validator: is_high_entropy_secret,
            },
            RuleDef {
                name: "CREDIT_CARD",
                category: FindingCategory::Pii,
                // Anchored on valid major IIN prefixes so preceding order/invoice numbers never swallow cards!
                regex: Regex::new(
                    r"\b(?:(?:4\d{3}|5[1-5]\d{2}|222[1-9]|22[3-9]\d|2[3-6]\d{2}|27[01]\d|2720|6011|65\d{2})[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}|3[47]\d{2}[ -]?\d{6}[ -]?\d{5}|4\d{12})\b",
                )
                .unwrap(),
                group: 0,
                validator: is_valid_luhn_card,
            },
            RuleDef {
                name: "SSN",
                category: FindingCategory::Pii,
                regex: Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").unwrap(),
                group: 0,
                validator: is_valid_ssn,
            },
            RuleDef {
                name: "PAN_IN",
                category: FindingCategory::Pii,
                // Leading `\b` + case-insensitive ONLY on keyword so `span: index1234a` never false-positives!
                regex: Regex::new(
                    r#"(?i:\b(?:pan|pan_no|pan_number|tax_id))['"]?\s*[:=#-]?\s*['"]?([A-Z]{5}[0-9]{4}[A-Z])['"]?\b"#,
                )
                .unwrap(),
                group: 1,
                validator: always_valid,
            },
            RuleDef {
                name: "AADHAAR_IN",
                category: FindingCategory::Pii,
                regex: Regex::new(
                    r#"(?i:\b(?:aadhaar|aadhar|uidai))['"]?\s*[:=#-]?\s*['"]?([2-9]\d{3}[ -]?\d{4}[ -]?\d{4})['"]?\b"#,
                )
                .unwrap(),
                group: 1,
                validator: always_valid,
            },
            RuleDef {
                name: "EMAIL",
                category: FindingCategory::Pii,
                regex: Regex::new(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{2,253}\.[A-Za-z]{2,12}\b")
                    .unwrap(),
                group: 0,
                validator: is_real_email,
            },
            RuleDef {
                name: "PHONE",
                category: FindingCategory::Pii,
                // Supports US/intl `+1 (415) 555-2671`, `(415) 555-2671`, AND Indian `+91 98765 43210`
                regex: Regex::new(
                    r"(?:\+\d{1,3}[\s.-]?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{5}[\s.-]?\d{5})\b|\(\d{3}\)\s?\d{3}-\d{4}\b)",
                )
                .unwrap(),
                group: 0,
                validator: always_valid,
            },
        ]
    })
}

fn process_ephemeral_key() -> &'static [u8; 32] {
    static KEY: OnceLock<[u8; 32]> = OnceLock::new();
    KEY.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(uuid::Uuid::new_v4().as_bytes());
        h.update(uuid::Uuid::new_v4().as_bytes());
        *h.finalize().as_bytes()
    })
}

fn secret_digest(rule_name: &str, raw: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new_keyed(process_ephemeral_key());
    h.update(rule_name.as_bytes());
    h.update(&[0u8]);
    h.update(raw.as_bytes());
    *h.finalize().as_bytes()
}

/// Persistent per-run placeholder state storing ONLY ephemeral keyed BLAKE3 digests (ZERO raw secrets!).
#[derive(Debug, Default, Clone)]
pub struct RunPlaceholderState {
    placeholders: HashMap<(&'static str, [u8; 32]), String>,
    rule_seq: HashMap<&'static str, usize>,
}

impl RunPlaceholderState {
    pub fn assign(&mut self, rule_name: &'static str, category: FindingCategory, raw: &str) -> String {
        let digest = secret_digest(rule_name, raw);
        let key = (rule_name, digest);
        if let Some(existing) = self.placeholders.get(&key) {
            return existing.clone();
        }
        let seq = self.rule_seq.entry(rule_name).or_insert(0);
        *seq += 1;
        let ph = format!("<{}:{}_{}>", category.as_str(), rule_name, *seq);
        self.placeholders.insert(key, ph.clone());
        ph
    }
}

/// Stateful per-run redactor guaranteeing consistent placeholder IDs across all turns/steps.
pub struct RunRedactor {
    mode: RedactMode,
    state: RunPlaceholderState,
    counts: BTreeMap<(&'static str, FindingCategory), usize>,
}

impl RunRedactor {
    pub fn new(mode: RedactMode) -> Self {
        Self {
            mode,
            state: RunPlaceholderState::default(),
            counts: BTreeMap::new(),
        }
    }

    pub fn with_state(mode: RedactMode, state: RunPlaceholderState) -> Self {
        Self {
            mode,
            state,
            counts: BTreeMap::new(),
        }
    }

    pub fn into_state(self) -> RunPlaceholderState {
        self.state
    }

    pub fn mode(&self) -> RedactMode {
        self.mode
    }

    /// Quick read-only check whether a string contains any secret/PII match.
    pub fn contains_finding(text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        let mut r = RunRedactor::new(RedactMode::Audit);
        r.process_str(text);
        !r.counts.is_empty()
    }

    /// Scan (and if `RedactMode::Redact`, scrub) a string using O(log K) interval overlap checks.
    pub fn process_str(&mut self, text: &str) -> String {
        if self.mode == RedactMode::Off || text.is_empty() {
            return text.to_string();
        }

        // Interval map `start -> (end, rule_name, category)` for O(log K) overlap rejection
        let mut accepted: BTreeMap<usize, (usize, &'static str, FindingCategory)> = BTreeMap::new();

        for rule in rules() {
            for caps in rule.regex.captures_iter(text) {
                if let Some(m) = caps.get(rule.group) {
                    let start = m.start();
                    let end = m.end();
                    if start >= end {
                        continue;
                    }
                    let matched = m.as_str();
                    if !(rule.validator)(matched) {
                        continue;
                    }
                    // Check previous interval starting <= start
                    if let Some((_, &(prev_end, _, _))) = accepted.range(..=start).next_back() {
                        if prev_end > start {
                            continue;
                        }
                    }
                    // Check next interval starting >= start
                    if let Some((&next_start, _)) = accepted.range(start..).next() {
                        if next_start < end {
                            continue;
                        }
                    }
                    accepted.insert(start, (end, rule.name, rule.category));
                }
            }
        }

        if accepted.is_empty() {
            return text.to_string();
        }

        let mut out = if self.mode == RedactMode::Redact {
            String::with_capacity(text.len())
        } else {
            String::new()
        };
        let mut cursor = 0usize;

        for (start, (end, rule_name, category)) in accepted {
            *self.counts.entry((rule_name, category)).or_insert(0) += 1;
            if self.mode == RedactMode::Redact {
                out.push_str(&text[cursor..start]);
                let raw = &text[start..end];
                let placeholder = self.state.assign(rule_name, category, raw);
                out.push_str(&placeholder);
                cursor = end;
            }
        }

        if self.mode == RedactMode::Redact {
            out.push_str(&text[cursor..]);
            out
        } else {
            text.to_string()
        }
    }

    /// Context-aware key+value scrubbing (closes the structured JSON / map bypass where the
    /// key name like `aws_secret_access_key`, `password`, `api_key`, `pan`, or `aadhaar`
    /// lives outside the string value).
    pub fn process_kv(&mut self, key: &str, value: &str) -> String {
        if self.mode == RedactMode::Off || value.is_empty() {
            return value.to_string();
        }
        let k = key.trim().to_ascii_lowercase();
        let trimmed = value.trim();

        let direct_rule: Option<(&'static str, FindingCategory)> = if !is_placeholder(trimmed) {
            if matches!(k.as_str(), "aws_secret_access_key" | "secret_access_key")
                && trimmed.len() == 40
                && trimmed
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'+' | b'='))
            {
                Some(("AWS_SECRET_KEY", FindingCategory::Secret))
            } else if matches!(k.as_str(), "pan" | "pan_no" | "pan_number" | "tax_id")
                && trimmed.len() == 10
                && trimmed.as_bytes()[..5].iter().all(|b| b.is_ascii_uppercase())
                && trimmed.as_bytes()[5..9].iter().all(|b| b.is_ascii_digit())
                && trimmed.as_bytes()[9].is_ascii_uppercase()
            {
                Some(("PAN_IN", FindingCategory::Pii))
            } else if matches!(k.as_str(), "aadhaar" | "aadhar" | "uidai")
                && trimmed.chars().filter(|c| c.is_ascii_digit()).count() == 12
                && trimmed.chars().next().is_some_and(|c| ('2'..='9').contains(&c))
            {
                Some(("AADHAAR_IN", FindingCategory::Pii))
            } else if matches!(
                k.as_str(),
                "api_key"
                    | "apikey"
                    | "secret_key"
                    | "secretkey"
                    | "access_token"
                    | "auth_token"
                    | "client_secret"
                    | "password"
                    | "passwd"
                    | "private_key"
            ) && is_high_entropy_secret(trimmed)
            {
                Some(("HIGH_ENTROPY_SECRET", FindingCategory::Secret))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((rule_name, cat)) = direct_rule {
            // Check if a more specific value-based rule (e.g. OPENAI_KEY/GITHUB_TOKEN/JWT) already catches it
            let before_count: usize = self.counts.values().sum();
            let scanned = self.process_str(value);
            let after_count: usize = self.counts.values().sum();
            if after_count > before_count {
                return scanned;
            }
            *self.counts.entry((rule_name, cat)).or_insert(0) += 1;
            return if self.mode == RedactMode::Redact {
                self.state.assign(rule_name, cat, trimmed)
            } else {
                value.to_string()
            };
        }

        self.process_str(value)
    }

    /// Recursively process BOTH keys and values of a `serde_json::Value` with key-aware context!
    pub fn process_json(&mut self, val: &mut Value) {
        if self.mode == RedactMode::Off {
            return;
        }
        self.process_json_inner(None, val);
    }

    fn process_json_inner(&mut self, key_hint: Option<&str>, val: &mut Value) {
        match val {
            Value::String(s) => {
                let next = match key_hint {
                    Some(k) => self.process_kv(k, s),
                    None => self.process_str(s),
                };
                if self.mode == RedactMode::Redact {
                    *s = next;
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    self.process_json_inner(None, item);
                }
            }
            Value::Object(map) => {
                let keys: Vec<String> = map.keys().cloned().collect();
                let mut rebuilt = serde_json::Map::with_capacity(map.len());
                let mut key_changed = false;
                for k in keys {
                    if let Some(mut v) = map.remove(&k) {
                        self.process_json_inner(Some(&k), &mut v);
                        let new_k = self.process_str(&k);
                        if self.mode == RedactMode::Redact && new_k != k {
                            key_changed = true;
                            rebuilt.insert(new_k, v);
                        } else {
                            rebuilt.insert(k, v);
                        }
                    }
                }
                let _ = key_changed;
                *map = rebuilt;
            }
            _ => {}
        }
    }

    pub fn findings(&self) -> Vec<RedactionFinding> {
        self.counts
            .iter()
            .map(|(&(rule_name, category), &count)| RedactionFinding {
                rule_name: rule_name.to_string(),
                category,
                count,
            })
            .collect()
    }

    pub fn take_step_findings(&mut self) -> Vec<RedactionFinding> {
        let out = self.findings();
        self.counts.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn detects_and_consistently_redacts_25_plus_secret_and_pii_patterns() {
        let mut red = RunRedactor::new(RedactMode::Redact);
        let pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtestkeydata1234567890\n-----END RSA PRIVATE KEY-----";
        let db_url = "postgresql://admin:Sup3rS3cretDBPass99@db.internal:5432/prod";
        let aws_akia = format!("{}{}", "AKIA", "IOSFODNN7EXAMPLE");
        let aws_asia = format!("{}{}", "ASIA", "IOSFODNN7EXAMPLE");
        let aws_sec = format!("{}{}", "wJalrXUtnFEMI/K7MDENG/", "bPxRfiCYEXAMPLEKEY");
        let gh_pat = format!("ghp_{}", "1234567890abcdefABCDEF1234567890abcd");
        let gh_fine = format!("github_pat_{}", "11AAAAAA0123456789_abcdefghijklmnop");
        let anth = format!("sk-ant-api03-{}", "XyZ1234567890abcdefghijklmno");
        let openrouter = format!("sk-or-v1-{}", "0123456789abcdef0123456789abcdef");
        let openai = format!("sk-proj-{}", "AbCdEf1234567890XyZwVu9876");
        let hf = format!("hf_{}", "AbCdEf1234567890XyZwVu9876");
        let gcp = format!("AIza{}", "SyDaB1234567890_abcdefghijklmnopqrst");
        let stripe_sk = format!("sk_live_{}", "51H1234567890abcdefgh");
        let stripe_rk = format!("rk_test_{}", "51H1234567890abcdefgh");
        let rzp = format!("rzp_live_{}", "1234567890abcd");
        let slack = format!("{}-{}-{}-{}", "xoxb", "1234567890", "1234567890", "AbCdEfGhIjKlMnOp");
        let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
        let bearer_hex = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
        let email = "alice.dev@acme-corp.io";
        let phone_us = "+1 (415) 555-2671";
        let phone_in = "+91 98765 43210";
        let ssn = "123-45-6789";
        let visa_after_num = "Order 12345 4111 1111 1111 1111"; // preceded by number!
        let amex = "3782 822463 10005"; // valid Luhn Amex

        let blob = format!(
            "{pem}\n{db_url}\n{aws_akia} {aws_asia}\n\"aws_secret_access_key\": \"{aws_sec}\"\n{gh_pat} {gh_fine}\n{anth} {openrouter} {openai}\n{hf} {gcp} {stripe_sk} {stripe_rk} {rzp} {slack}\n{jwt}\nBearer {bearer_hex}\n\"password\": \"SuperSecretPass123456\"\n{email} {phone_us} {phone_in} {ssn}\n{visa_after_num} {amex}\n\"pan\": \"ABCDE1234F\" \"aadhaar\": \"2345 6789 0123\""
        );
        let out = red.process_str(&blob);

        for secret in [
            "MIIEpAIBAAKCAQEAtestkeydata1234567890",
            "Sup3rS3cretDBPass99",
            &aws_akia,
            &aws_asia,
            &aws_sec,
            &gh_pat,
            &gh_fine,
            &anth,
            &openrouter,
            &openai,
            &hf,
            &gcp,
            &stripe_sk,
            &stripe_rk,
            &rzp,
            &slack,
            jwt,
            bearer_hex,
            "SuperSecretPass123456",
            email,
            phone_us,
            phone_in,
            ssn,
            "4111 1111 1111 1111",
            amex,
            "ABCDE1234F",
            "2345 6789 0123",
        ] {
            assert!(!out.contains(secret), "LEAKED secret: {secret}\nOut:\n{out}");
        }
        assert!(out.contains("<SECRET:PEM_PRIVATE_KEY_1>"));
        assert!(out.contains("<SECRET:DB_URL_SECRET_1>"));
        assert!(out.contains("<SECRET:AWS_ACCESS_KEY_1>"));
        assert!(out.contains("<SECRET:AWS_ACCESS_KEY_2>"));
        assert!(out.contains("<SECRET:AWS_SECRET_KEY_1>"));
        assert!(out.contains("<PII:CREDIT_CARD_1>"));
        assert!(out.contains("<PII:CREDIT_CARD_2>"));

        // Consistent placeholders across turns via RunPlaceholderState!
        let state = red.into_state();
        let mut red2 = RunRedactor::with_state(RedactMode::Redact, state);
        let turn2 = red2.process_str(&format!("Again {openai} and {email}"));
        assert!(turn2.contains("<SECRET:OPENAI_KEY_1>"));
        assert!(turn2.contains("<PII:EMAIL_1>"));
    }

    #[test]
    fn structured_json_objects_and_keys_are_redacted_with_context() {
        let mut red = RunRedactor::new(RedactMode::Redact);
        let mut v = json!({
            "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "password": "SuperSecretPassword123456",
            "pan": "ABCDE1234F",
            "aadhaar": "2345 6789 0123",
            "nested": {
                "alice@acme.io": "AKIAIOSFODNN7EXAMPLE"
            }
        });
        red.process_json(&mut v);
        let s = v.to_string();
        assert!(!s.contains("wJalrXUtnFEMI"));
        assert!(!s.contains("SuperSecretPassword123456"));
        assert!(!s.contains("ABCDE1234F"));
        assert!(!s.contains("2345 6789 0123"));
        assert!(!s.contains("alice@acme.io"));
        assert!(!s.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(s.contains("<SECRET:AWS_SECRET_KEY_1>"));
        assert!(s.contains("<PII:EMAIL_1>"));
    }

    #[test]
    fn zero_false_positives_on_adversarial_clean_code() {
        let mut red = RunRedactor::new(RedactMode::Redact);
        let clean_code = r#"
            const GIT_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
            const COMMIT = "8df3636a1b2c3d4e5f60718293a4b5c6d7e8f901";
            const RUN_UUID = "550e8400-e29b-41d4-a716-446655440000";
            const SERVICE_SLUG = "sk-deployment-configuration-service";
            const ASSET_IMG = "logo@2x.png";
            const SPAN_NOTE = "span: index1234a";
            const INVALID_SSN = "000-12-3456 666-12-3456 900-12-3456";
            const NOT_A_CARD = "4111 1111 1111 1112";
            const VERSION = "v2.0.0-alpha.12";
            const IP_PORT = "127.0.0.1:8787";
            const PH = "<SECRET:HIGH_ENTROPY_SECRET_1>";
            @dataclass
            def parse_query_params(raw: str) -> dict:
                return {"status": "ok", "code": 200}
        "#;
        let out = red.process_str(clean_code);
        assert_eq!(out, clean_code);
        assert!(
            red.findings().is_empty(),
            "unexpected false positives: {:?}",
            red.findings()
        );
    }

    #[test]
    fn redact_mode_ordering_enforces_monotonic_floor() {
        assert!(RedactMode::Off < RedactMode::Audit);
        assert!(RedactMode::Audit < RedactMode::Redact);
        assert_eq!(RedactMode::Redact.max(RedactMode::Off), RedactMode::Redact);
        assert_eq!(RedactMode::Audit.max(RedactMode::Redact), RedactMode::Redact);
    }
}
