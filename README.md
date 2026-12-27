# RolloutDB

**ClickHouse + DuckDB for AI Agent Trajectories** — a single, zero-dependency Rust binary with an embedded LangSmith-style Studio UI, BLAKE3 Merkle-DAG prefix deduplication, KV prompt cache-bust forensics, ATQL structural queries, Hybrid BM25 + Vector RRF search, on-ingest secret/PII redaction, drop-in LLM proxy, built-in 12-tool MCP server, and zero-drift GRPO / DPO / Apache Parquet RL exports.

---

## Why RolloutDB?

Multi-turn AI agents resend the entire conversation history and tool schemas on every turn (`O(T²)` storage bloat), suffer silent KV prompt cache busts that burn 3–10× token budgets, and lose exact token IDs / logprobs needed for RL post-training (GRPO / RLVR / DPO).

RolloutDB solves all three in **one embedded binary** — no Docker Compose, no Postgres, no ClickHouse cluster, no external vector DB:

- **BLAKE3 Merkle-DAG Prefix Store + Zstd**: Content-addresses every prompt message and tool schema across turns and rollouts, turning `O(T²)` agent histories into `O(T)` storage (**16.4×** raw dedup / **18.5×** with Zstd on 500 varied 12-turn rollouts).
- **Prompt Cache-Bust Forensics (`ANALYZE CACHE`)**: Automatically pinpoints exact turns where KV caches invalidated (`timestamp_injected`, `tool_schema_reordered`, `system_prompt_changed`, `history_mutated`, `context_truncated`) with wasted token & USD estimates.
- **ATQL + Hardened Read-Only SQL**: Run full SQL (`SELECT`/`WITH`/`EXPLAIN`) plus structural trajectory pattern matching (`SEQ_MATCH`, `WHERE TRAJECTORY '...'`), LCS step diffs (`DIFF`), pass-vs-fail divergence (`DIVERGE`), failure clustering (`TOP ERRORS`), zero-copy CoW branching (`FORK`), and `HYBRID SEARCH`.
- **Hybrid BM25 + Vector RRF Search**: 100% offline 256-dim Unicode character n-gram + domain-concept embeddings quantized to `int8`, fused with SQLite FTS5 BM25 via Reciprocal Rank Fusion (`k=60`), plus isolated external embedding namespaces (`POST /api/v1/steps/:span_id/embedding`).
- **On-Ingest Secret & PII Redactor (`rolloutdb-redact`)**: 22+ high-precision detectors (AWS, GitHub, OpenAI, Anthropic, Stripe, Slack, PEM keys, DB URLs, JWTs, Luhn credit cards, SSN, PAN/Aadhaar, emails, phones) with monotonic server floors (`off < audit < redact`), deterministic per-run placeholders (`<SECRET:AWS_ACCESS_KEY_1>`), atomic audit trails, and automatic RL tensor scrubbing on redacted steps.
- **Zero-Drift RLVR Exports**: Exact `token_ids` (ZigZag/LEB128), `logprobs` (`f16`), and bit-packed `loss_mask` exported to **GRPO JSONL**, **Binary `.rlpack`**, **DPO Preference Pairs**, and **Zstd Apache Parquet** (`runs.parquet` + `steps.parquet`).
- **Universal Ingestion**: Transparent OpenAI `/v1/chat/completions` & Anthropic `/v1/messages` streaming proxy, OpenTelemetry OTLP JSON (`POST /v1/traces` with `gen_ai.*` & multi-batch merge), Harbor/Inspect `.eval`, ATIF, Apache Parquet round-trip, HTTP(S) URLs, and `hf://datasets/...`.
- **Embedded LangSmith-Style Studio v2 UI**: 5 dedicated views (**Traces & Runs + Hybrid RRF**, **Diff & Divergence Lab + Top Errors**, **Cache Health & Redaction Audit**, **RLVR Export Studio**, **ATQL SQL Console**) compiled directly into the Rust binary via `rust-embed`.

---

## Architecture

```mermaid
flowchart LR
    A["Agents & Frameworks<br/>(OpenAI / Anthropic SDK, OTel OTLP,<br/>Python / TS SDK, CLI)"] --> P["Transparent Proxy & Ingest<br/>(/v1/chat/completions, /v1/messages,<br/>/v1/traces, /api/v1/ingest)"]
    P --> R["On-Ingest Redactor<br/>(off / audit / redact floor)"]
    R --> M["BLAKE3 Merkle-DAG + Zstd<br/>Prefix Block Store"]
    M --> DB[("SQLite WAL + FTS5 BM25<br/>+ int8 Vector Index + RL Tensors")]
    DB --> Q["ATQL & Forensics Engine<br/>(SQL, SEQ_MATCH, CACHE,<br/>DIFF, DIVERGE, FORK, RRF)"]
    DB --> E["Zero-Drift Exporters<br/>(GRPO JSONL, .rlpack,<br/>DPO Pairs, Apache Parquet)"]
    Q --> UI["Embedded Studio v2 UI<br/>(React 19 + Tailwind v4)"]
    Q --> MCP["Built-in 12-Tool MCP Server<br/>(HTTP /mcp + stdio)"]
```

---

## Reproducible Benchmarks

Measured on a **GRPO `G=10` shared-task workload** (**500 realistic 12-turn SWE trajectories = 6,000 steps, 96,000 exact RL tokens**, non-repetitive 2.5 KiB system prompt + per-attempt varied reasoning & tool outputs) using the release binary via `python benchmarks/run_bench.py --runs 500 --turns 12` (full JSON output in [`benchmarks/latest_results.json`](benchmarks/latest_results.json)):

| Metric | Measured Result |
|---|---|
| **Prompt Message Payload (Raw vs. Merkle Dedup)** | `6.69 MiB` → `418.2 KiB` (**16.4×** dedup) |
| **Prompt Message Payload (Merkle + Zstd)** | `6.69 MiB` → `370.8 KiB` (**18.5×** total compression) |
| **Checkpointed SQLite + FTS5 + Vector + RL Tensors vs. Raw JSONL** | `13.16 MiB` vs `23.71 MiB` (**1.80×** smaller with full indexes) |
| **End-to-End HTTP Batch Ingest (Merkle + Zstd + FTS5 + Embeddings)** | **1,288 steps/sec** (`107.3 runs/sec`, `4.66s` total) |
| **Zero-Copy CoW `FORK`** | **10.98 ms** p50 / `25.60 ms` p95 |
| **SQL `GROUP BY` Analytics** | **11.18 ms** p50 / `27.38 ms` p95 |
| **`ANALYZE CACHE` (Merkle KV Forensics)** | **15.21 ms** p50 / `27.88 ms` p95 |
| **LCS Step-by-Step Trajectory `DIFF`** | **18.07 ms** p50 / `30.31 ms` p95 |
| **Hybrid BM25 + Vector `RRF` Search (6,000 steps)** | **26.15 ms** p50 / `41.94 ms` p95 |
| **`SEQ_MATCH` (`3× bash ERROR` across 500 runs)** | **403.07 ms** p50 / `417.87 ms` p95 |
| **Exact RL Round-Trip Fidelity (All 500 GRPO records)** | **0 / 96,000** token drift, **0** mask drift, `0.00006` max fp16 lp err (`.rlpack`: `1,974.3 KiB`) |

---

## 30-Second Quickstart

### Build & Launch with Seeded Demo Trajectories

```bash
# 1. Build Studio UI bundle (only needed if editing ui/)
cd ui && pnpm install && pnpm build && cd ..

# 2. Build single-binary RolloutDB
cargo build --release --bin rolloutdb

# 3. Start server + Studio UI with realistic seeded agent traces
./target/release/rolloutdb --db rolloutdb.db serve --seed --port 8787
```

Open **`http://127.0.0.1:8787`** to explore the embedded LangSmith-style Studio UI.

---

## Drop-In Transparent LLM Proxy

Capture every multi-turn OpenAI or Anthropic call (sync or SSE streaming) with zero code changes:

```bash
# OpenAI SDK / Codex / LangChain / CrewAI
export OPENAI_BASE_URL="http://127.0.0.1:8787/v1"

# Anthropic SDK / Claude Code
export ANTHROPIC_BASE_URL="http://127.0.0.1:8787"
```

Pass `x-rolloutdb-run-id: <id>` to group multiple turns under one trajectory, and `x-rolloutdb-redact: redact` to enforce on-ingest scrubbing per request.

---

## Built-In MCP Server (12 Tools)

Let Claude Code, Cursor, or Codex query your agent failures, inspect cache busts, and fork traces directly.

**Streamable HTTP (`http://127.0.0.1:8787/mcp`)** or **Stdio (`rolloutdb mcp`)**:

```json
{
  "mcpServers": {
    "rolloutdb": {
      "command": "rolloutdb",
      "args": ["--db", "rolloutdb.db", "mcp"]
    }
  }
}
```

Available tools: `stats`, `sql`, `search`, `hybrid_search`, `seq_match`, `analyze_cache`, `diff_trajectories`, `diverge`, `top_errors`, `show_trace`, `fork_trace`, `export_rl_batch`.

---

## Multi-Format Ingestion & On-Ingest Redaction

```bash
# Ingest local JSON, JSONL, OTLP JSON, Harbor/Inspect .eval, ATIF, or Parquet dir
rolloutdb ingest ./traces.jsonl --redact-pii
rolloutdb ingest ./eval_results.eval --redact audit
rolloutdb ingest ./exported_parquet_dir/

# Ingest directly from HTTPS or Hugging Face datasets
rolloutdb ingest hf://datasets/org/repo/trajectories.jsonl --redact redact

# Send OpenTelemetry OTLP/HTTP JSON traces (gen_ai.* semantic conventions)
curl -X POST http://127.0.0.1:8787/v1/traces \
  -H "Content-Type: application/json" \
  -H "x-rolloutdb-redact: redact" \
  -d @otlp_trace.json
```

**Redaction Modes (`--redact off | audit | redact` or `--redact-pii`):**
- `off`: No scanning.
- `audit` (default): Logs rule + category + counts into `redaction_events` (zero raw secrets stored) without modifying payloads.
- `redact`: Replaces secrets/PII with consistent per-run placeholders (`<SECRET:AWS_ACCESS_KEY_1>`, `<PII:EMAIL_1>`), clears RL `token_ids` on scrubbed steps so raw secret tokens cannot leak into exports, and enforces a monotonic floor so clients cannot downgrade server redaction policy.

---

## ATQL Cheat Sheet

Run via Studio UI (**ATQL SQL Console**), CLI (`rolloutdb query "..."`), HTTP (`POST /api/v1/query`), or MCP:

```sql
-- Standard read-only SQLite SQL with inline structural trajectory filter
SELECT run_id, name, model, status, ROUND(total_cost_usd, 4) AS cost
FROM runs
WHERE TRAJECTORY 'TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)'
ORDER BY total_cost_usd DESC;

-- Structural sequence search (`->` direct next, `>>` eventually followed by)
SEQ_MATCH 'TOOL(edit_file) >> TOOL(pytest, OK)' LIMIT 50;

-- Hybrid BM25 + Vector RRF semantic search (100% offline)
HYBRID SEARCH 'network connection timeout retry' LIMIT 10;

-- Merkle-DAG KV prompt cache-bust forensics
ANALYZE CACHE 'run_django_fail_02';

-- LCS side-by-side step diff & pass-vs-fail divergence
DIFF TRAJECTORIES 'run_django_pass_01' VS 'run_django_fail_02';
DIVERGE 'run_django_pass_01' VS 'run_django_fail_02';

-- Cohort failure clustering & zero-copy CoW branching
TOP ERRORS DATASET 'swe-bench-lite' LIMIT 15;
FORK 'run_django_fail_02' AT STEP 2;

-- Mine DPO chosen/rejected preference pairs
MINE DPO PAIRS DATASET 'swe-bench-lite' MIN_MARGIN 0.5;
```

---

## Zero-Dependency SDKs

### Python SDK (`sdk/python`, stdlib only)

```python
from rolloutdb import RolloutDB

db = RolloutDB("http://127.0.0.1:8787", redact_mode="redact")

with db.session(project="swe", dataset="bench", task_id="issue-42", model="qwen3-32b") as s:
    s.llm_step(
        input_messages=[{"role": "user", "content": "Fix failing auth test"}],
        output_text="Running pytest...",
        input_tokens=420,
        output_tokens=32,
        cached_tokens=300,
    )
    s.tool_step("pytest", output_text="14 passed")
    s.set_reward(1.0)

hits = db.hybrid_search("login credential expired", limit=10)
grpo_rows = db.export_grpo(dataset="bench", nonzero_variance_only=True, require_token_ids=True)
```

### TypeScript SDK (`sdk/ts`, native `fetch`, ESM)

```ts
import { RolloutDBClient } from '@rolloutdb/sdk';

const db = new RolloutDBClient({ baseUrl: 'http://127.0.0.1:8787', redactMode: 'redact' });

const diff = await db.diff('run_django_pass_01', 'run_django_fail_02');
const hits = await db.hybridSearch({ query: 'redis connection timeout', limit: 10 });
const parquetBytes = await db.exportBytes({ format: 'parquet_runs', dataset: 'swe-bench-lite' });
```

---

## Repository Layout

```text
rolloutdb/
├── crates/
│   ├── rolloutdb-redact/   # 22+ high-precision secret & PII detectors, O(log K) overlap filter
│   ├── rolloutdb-core/     # SQLite WAL, BLAKE3 Merkle-DAG, ATQL, SEQ_MATCH, RRF, Importers, RL Exports
│   ├── rolloutdb-server/   # Axum REST API, OpenAI/Anthropic proxy, OTLP /v1/traces, MCP, rust-embed UI
│   └── rolloutdb-cli/      # Single-binary `rolloutdb` CLI
├── ui/                     # Embedded LangSmith-style Studio v2 (React 19 + TS + Tailwind v4)
├── sdk/
│   ├── python/             # Zero-dependency Python SDK + integration tests
│   └── ts/                 # Zero-dependency TypeScript ESM SDK + Node tests
├── benchmarks/             # Reproducible 500-trajectory benchmark suite + latest_results.json
└── PRD.md                  # Full v1 + v2 product & engineering specification
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
