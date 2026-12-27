# RolloutDB — Product Requirements Document (v1 & v2)

> **One-line pitch:** *ClickHouse + DuckDB for AI agent trajectories* — a single-binary, zero-setup Rust database with Merkle-DAG prefix deduplication, exact token-ID/logprob storage, prompt-cache bust forensics, ATQL trajectory SQL, built-in MCP, on-ingest secret redaction, and an embedded LangSmith-grade UI.

---

## 1. Research Foundation & Competitive Landscape

### 1.1 Academic & Systems Papers Grounding This Architecture

| Paper / Work | Core Mechanism | How RolloutDB Applies It |
|---|---|---|
| **SGLang / RadixAttention** (Zheng et al., 2024) | Prefix radix trees share KV cache across multi-turn agent calls; any prefix mutation invalidates downstream cache hits. | **Merkle-DAG Prefix Block Store** (`BLAKE3` content-addressed message/token chunks) achieves 5×–15× compression and powers exact **`ANALYZE CACHE`** turn-by-turn bust detection. |
| **KVFlow** (Pan et al., 2025) & **StepKV** (Feng et al., 2026) | Treats multi-turn agent steps (not flat tokens) as first-class retention and workflow-graph units to prevent reasoning-continuity disruption. | **Step-first trajectory schema** linking `run_id → step_index → parent_span_id` with native step-level `SEQ_MATCH`, `DIFF`, `DIVERGE`, and CoW `FORK`. |
| **ReCache** (2025/2026) & **AKV / PORTAL** (2025/2026) | Tool-schema reordering and dynamic timestamp injection silently destroy prompt-cache hit rates in tool-using agents. | Automated root-cause classification in `ANALYZE CACHE`: `system_prompt_changed`, `tool_schema_reordered`, `history_mutated`, `timestamp_injected`, plus exact wasted USD calculation. |
| **DeepSeekMath / GRPO** (Shao et al., 2024) & **RLVR / DAPO** (2025) | Group-relative RL requires exact sampled `token_ids`, `logprobs`, assistant-only `loss_mask`, and non-zero within-group reward variance. | First-class delta/varint-packed `token_ids`, `f16` `logprobs`, bit-packed `loss_mask`, and 1-command **GRPO / DPO batch exporter** with automatic zero-variance group filtering (0% retokenization drift). |
| **Reciprocal Rank Fusion (RRF)** (Cormack, Clarke & Büttcher, SIGIR 2009) | Score-agnostic rank fusion `1 / (k + r_bm25) + 1 / (k + r_vec)` outperforms brittle score normalization across lexical and dense retrievers. | Native **hybrid BM25 (FTS5) + quantized cosine vector `RRF(k=60)`** retrieval directly inside trajectory search (v2). |
| **OpenTelemetry GenAI Semantic Conventions (`gen_ai.*`)** (CNCF SIG, 2025–2026) | Vendor-neutral span attributes for models, tool calls, token usage, finish reasons, and multi-agent hierarchies. | First-class OTLP JSON ingestion mapping `gen_ai.*` attributes directly into RolloutDB runs/steps (v2). |

### 1.2 Open-Source & Commercial Competitive Analysis

| Product | Strengths | Gaps RolloutDB Closes |
|---|---|---|
| **MaxQ (`maxquery.dev`)** | Laser-focused on RL rollouts: preserves exact `token_ids` + `logprobs`, `fork`, `diverge`, `top_errors`, hosted MCP. | **Closed-source hosted server** (private beta); no self-hosted single binary; no LangSmith-style visual waterfall UI; no prompt-cache bust root-cause analyzer. |
| **TrajectDB (`future-agi/trajectdb`)** | Single-binary Rust, ATQL (`TRAJECTORY`, `SHOW TREE`, `DIFF`, `ANALYZE CACHE`), Apache-2.0. | Kitchen-sink enterprise scope (Multi-Raft, LiDAR, PQ TLS, separate Python Studio proxy); heavy cognitive load; no built-in zero-code OpenAI/Anthropic capture proxy or embedded single-binary React UI. |
| **Langfuse / Arize Phoenix** | Great visual trace trees, OTel support, wide adoption. | Requires Postgres + ClickHouse + Redis/Docker stack; stores duplicate full prompts per turn (`O(N²)` bloat); no exact `token_ids`/`logprobs` RLVR export, no `SEQ_MATCH` trajectory regex, no CoW `FORK`. |
| **LangSmith** | Best-in-class developer UX (high-density run table, split-pane call tree + latency waterfall, clean I/O diff tabs). | Proprietary SaaS; tied to LangChain; no local single-binary DuckDB workflow; no RL token-ID packing or Merkle prefix dedup. |

### 1.3 RolloutDB Positioning
- **Zero-ops like DuckDB:** One Rust binary (`rolloutdb`), single local directory/file, zero Docker/Postgres/ClickHouse required.
- **RL-native like MaxQ:** Exact `token_ids`, `logprobs`, `loss_mask`, `FORK`, `DIVERGE`, `top_errors`, and GRPO/DPO batch export.
- **Forensics-rich like TrajectDB:** Merkle-DAG prefix deduplication, `ANALYZE CACHE`, `SEQ_MATCH` structural trajectory regex, LCS `DIFF`, and Apache Parquet export.
- **Clean UX like LangSmith:** Embedded React + Tailwind Studio UI served directly from the single binary (no external Studio proxy or Node runtime needed at runtime).
- **Security-first:** Built-in on-ingest secret & PII scrubbing (v2) before any trace touches disk or training exports.

---

## 2. Architecture Overview

```text
  Claude Code / Codex / Hermes / vLLM / Python / TS / OTLP / JSONL / Harbor
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
   Drop-In LLM Proxy       REST / OTLP / CLI        MCP Server
  (/v1/chat/completions   (/api/v1/ingest,         (/mcp HTTP &
   /v1/messages)           rolloutdb ingest)        stdio JSON-RPC)
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 ▼
              [v2] On-Ingest Secret & PII Redactor
               (Regex + Entropy + Consistent Tags)
                                 │
                                 ▼
  ┌──────────────────────────────────────────────────────────┐
  │                 rolloutdb-core (Rust)                    │
  │  ┌──────────────────────┐  ┌──────────────────────────┐  │
  │  │ Merkle Prefix Store  │  │ SQLite WAL + FTS5 Engine │  │
  │  │ BLAKE3 DAG + Zstd    │  │ Runs / Steps / Evals     │  │
  │  │ Bit-packed TokenIDs  │  │ ATQL Parser & Evaluator  │  │
  │  │ f16 Logprobs + Mask  │  │ [v2] Vector + RRF Index  │  │
  │  └──────────────────────┘  └──────────────────────────┘  │
  │  Forensics: SEQ_MATCH · ANALYZE CACHE · DIFF · DIVERGE   │
  │  Lineage: CoW FORK · Replay · Parquet / GRPO / DPO       │
  └──────────────────────────────────────────────────────────┘
                                 │
                                 ▼
      Embedded LangSmith-Style Web UI (React + Tailwind)
       (Compiled into static assets via rust-embed, SSE)
```

### Workspace Layout (Cargo Workspace + Embedded UI + SDKs)
```text
rolloutdb/
├── Cargo.toml
├── PRD.md
├── README.md
├── LICENSE                       # Apache-2.0
├── crates/
│   ├── rolloutdb-core/           # Storage, Merkle prefix DAG, token codec, SQLite+FTS5, ATQL, forensics, export
│   ├── rolloutdb-redact/         # [v2] On-ingest secret & PII redactor with reversible per-run placeholders
│   ├── rolloutdb-server/         # Axum HTTP API, SSE live stream, OpenAI/Anthropic proxy, MCP HTTP, embedded UI
│   └── rolloutdb-cli/            # Single binary `rolloutdb` (serve, ingest, query, cache, diff, fork, export, mcp, bench)
├── ui/                           # React 19 + TypeScript + Tailwind v4 LangSmith-style UI (built to ui/dist, embedded)
├── sdk/
│   ├── python/                   # [v2] Zero-dep Python SDK (`rolloutdb`) + pytest suite
│   └── ts/                       # [v2] Zero-dep TypeScript SDK (`@rolloutdb/sdk`) + tests
└── benchmarks/                   # [v2] Reproducible dedup, query latency, and RL-export benchmarks
```

---

## 3. Version 1 (v1.0.0) — Core Trajectory DB, Forensics, Proxy, MCP & LangSmith-Style UI

### v1 Scope & Goals
Deliver a complete, rock-solid single-binary Rust database that captures real agent trajectories, deduplicates prefixes via a BLAKE3 Merkle DAG, stores exact token IDs/logprobs/loss masks, answers SQL + `SEQ_MATCH` + `ANALYZE CACHE` + `DIFF` + `DIVERGE` + `FORK`, exports GRPO/Parquet batches, exposes a working MCP server, and ships an embedded LangSmith-style web UI.

### v1 Phased Plan (Every Phase: Build → Review Subagent → Fix → Push)

#### **Phase 1.1: Core Storage Engine, Merkle-DAG Prefix Store & Exact Token Codec**
- Cargo workspace scaffold (`rolloutdb-core`, `rolloutdb-server`, `rolloutdb-cli`).
- **Merkle-DAG Prefix Block Store (`merkle.rs`):**
  - Content-addressed `BLAKE3` hashing of canonical message/prompt blocks & cumulative prefix chain hashes (`prefix_hash = blake3(prev_hash || block_hash)`).
  - `zstd`-compressed block storage in SQLite/disk blob table with ref-counting and exact storage telemetry (`raw_bytes`, `dedup_bytes`, `compressed_bytes`, `dedup_ratio`).
- **Exact Token Codec (`token_codec.rs`):**
  - ZigZag + LEB128 delta bit-packing for `Vec<u32>` `token_ids` (bit-exact round-trip).
  - IEEE-754 `f16` (`half`) encoding for `logprobs`.
  - Compact bitset (`Vec<u8>`) encoding for `loss_mask` (assistant vs. tool-observation token masking).
- **Relational Schema (`schema.rs` & `store.rs`):**
  - Tables: `runs`, `steps`, `prefix_blocks`, `evals`, `forks`, `steps_fts` (FTS5 BM25 virtual table auto-synced via triggers).
  - Full CRUD + batch ingest + deterministic reconstruction of any run's full message history and exact token/logprob arrays.
- **Verification Gate:** Unit & property tests proving bit-exact round-trip of `token_ids`/`logprobs`/`loss_mask`, ≥5× prefix deduplication on synthetic 20-turn agent runs, and zero data loss across restarts.

#### **Phase 1.2: ATQL Query Engine, Forensics (`SEQ_MATCH`, `ANALYZE CACHE`, `DIFF`, `DIVERGE`, `FORK`) & RL Export**
- **Safe SQL & ATQL Engine (`atql.rs`):**
  - Read-only SQL execution (`SELECT` / `WITH` / `EXPLAIN`) with query timeout & row cap.
  - Custom ATQL commands parsed cleanly into structured JSON + tabular results:
    - `TRAJECTORY` / `SEQ_MATCH`: Structural step pattern engine supporting `LLM`, `TOOL`, `TOOL(name)`, `TOOL(ERROR)`, `AGENT`, `RETRIEVER`, `->` (direct next), `>>` (eventually followed by), `{>=k}` / `{k}` repetition.
    - `ANALYZE CACHE '<run_id>'`: Walks cumulative Merkle prefix hashes turn-by-turn across all LLM steps, detects exact first divergence turn & message/token offset, classifies root cause (`system_prompt_changed`, `tool_schema_changed`, `history_mutated`, `timestamp_injected`, `clean_prefix_hit`), and computes wasted input tokens & estimated wasted USD.
    - `DIFF TRAJECTORIES '<run_a>' VS '<run_b>'`: Real LCS alignment across steps returning `EQUAL`, `INSERT`, `DELETE`, `MODIFIED` with tool-name, argument, status, token, and latency deltas.
    - `DIVERGE`: Both pairwise (`DIVERGE '<pass_id>' VS '<fail_id>'`) and cohort-level (`top_errors` ranked across failing vs. passing runs for a dataset/task).
    - `FORK '<run_id>' AT STEP <k>`: Zero-copy CoW branch creating a new `run_id` referencing the parent's Merkle prefix blocks up to step `k` (`parent_run_id`, `fork_step`) and returning exact reconstructed messages + remaining tool-playback cassettes.
- **RL & Parquet Exporter (`export.rs`):**
  - Native **Apache Parquet** export (`runs.parquet`, `steps.parquet`).
  - Packed **GRPO / RLVR JSONL + binary `.rlpack`** export preserving exact `token_ids`, `logprobs`, `loss_mask`, `reward`, with `--nonzero-variance-only` group filtering and `MINE DPO PAIRS` (best passing vs. worst failing per `task_id`).
- **Verification Gate:** Comprehensive tests covering every ATQL operator, cache-bust classification across all 4 bust types, LCS diff accuracy, CoW fork zero-extra-prefix-bytes proof, Parquet readability, and GRPO variance filtering.

#### **Phase 1.3: HTTP API, Drop-In LLM Proxy, Live SSE, MCP Server & CLI**
- **Axum Server (`rolloutdb-server`):**
  - REST endpoints: `/api/v1/stats`, `/api/v1/runs`, `/api/v1/runs/:id`, `/api/v1/ingest`, `/api/v1/query` (SQL + ATQL), `/api/v1/seq-match`, `/api/v1/runs/:id/cache`, `/api/v1/diff`, `/api/v1/diverge`, `/api/v1/top-errors`, `/api/v1/runs/:id/fork`, `/api/v1/export`, `/api/v1/stream` (SSE real-time run/step push).
  - **Drop-In Proxy:** `POST /v1/chat/completions` (OpenAI / vLLM / OpenRouter — both non-streaming and SSE streaming, capturing `logprobs`, `token_ids`, `tool_calls`, `usage`, cost) and `POST /v1/messages` (Anthropic Messages API) with configurable upstream URL + zero-failure pass-through.
  - **Built-In MCP Server:** Streamable HTTP JSON-RPC 2.0 at `POST /mcp` AND stdio `rolloutdb mcp` exposing: `stats`, `sql`, `search`, `seq_match`, `analyze_cache`, `diff_trajectories`, `diverge`, `top_errors`, `show_trace`, `fork_trace`, `export_rl_batch`.
- **CLI (`rolloutdb-cli`):**
  - Subcommands: `serve`, `seed` (loads realistic multi-turn coding/tool agent sample dataset including cache busts, retry loops, passing/failing RL groups!), `ingest`, `query`, `seq-match`, `cache`, `diff`, `diverge`, `fork`, `export`, `stats`, `mcp`.
- **Verification Gate:** Integration tests against live loopback server testing mock-upstream OpenAI streaming + non-streaming proxy capture, Anthropic proxy capture, every REST endpoint, live SSE delivery, and MCP JSON-RPC `initialize` + `tools/list` + `tools/call`.

#### **Phase 1.4: Embedded LangSmith-Style Web UI (v1)**
- Clean React 19 + TypeScript + Tailwind v4 SPA built to `ui/dist` and embedded directly into the `rolloutdb` binary via `rust-embed` (served at `/`).
- **Design System (LangSmith-inspired):** Crisp light-first palette (`#FFFFFF` cards, `#F8FAFC` sidebar/chrome, `#E2E8F0` 1px borders, `#0F172A` ink, `#2563EB` cobalt accent, `#059669` pass emerald, `#DC2626` error crimson, `#D97706` cache-bust amber, tabular monospace numbers, dark-mode toggle).
- **Views:**
  1. **Traces / Runs Explorer:** KPI header strip (Total Runs, Pass Rate, P50/P95 Latency, Total Cost, Merkle Dedup Ratio, Cache Waste `$`), instant filter bar (Project, Status, Model, Tool, `SEQ_MATCH` pattern, full-text search), dense sortable runs table with live SSE indicator.
  2. **Trace Waterfall & Inspector (LangSmith Split-Pane):** Left = hierarchical Call Tree + proportional Gantt latency waterfall with kind badges (`AGENT`, `LLM`, `TOOL`, `ERROR`), token/cost pills, and inline **Cache Bust** warning badges. Right = tabbed inspector (**Overview / Messages**, **Tool Calls**, **Token IDs & Logprobs**, **Prompt Cache Analysis**, **Raw JSON**) + **1-click `Fork at Step k`** modal.
  3. **ATQL SQL Console:** Query editor with one-click example templates, syntax-highlighted results table, execution time pill, and JSON/CSV download.
- **v1 End-to-End Test & Release Gate:** Full automated E2E suite + live browser visual verification via browser subagent (no console errors, all views verified on real seeded + proxied data) → tag & push **`v1.0.0`**.

---

## 4. Version 2 (v2.0.0) — Hybrid Vector+BM25 RRF Search, On-Ingest Secret/PII Redactor, Multi-Format Importers, Studio Diff/RL Lab, SDKs & Benchmarks

### v2 Scope & Goals
Elevate RolloutDB from an awesome local engine into a complete, production-ready open-source platform: hybrid lexical+semantic search, Prism-inspired secret/PII scrubbing at ingest, OTLP/ATIF/Harbor/Parquet multi-format ingestion, LangSmith+ Studio views (Side-by-Side Diff, Divergence & Top-Errors Clustering, Storage & Cache Health Analytics, Interactive RLVR/GRPO Exporter), zero-dependency Python & TypeScript SDKs, and reproducible benchmarks.

### v2 Phased Plan (Every Phase: Build → Review Subagent → Fix → Push)

#### **Phase 2.1: On-Ingest Secret & PII Redactor (`rolloutdb-redact`)**
- Dedicated Rust crate running on every ingest/proxy path (configurable: `off | audit | redact`, default `audit` with 1-flag `--redact-pii` / per-request header):
  - High-precision detectors for: AWS Access Keys, GitHub PATs (`ghp_`, `github_pat_`), OpenAI/Anthropic/OpenRouter/HF/Stripe/Razorpay keys, JWTs, PEM private keys, Bearer tokens, generic high-entropy secrets (Shannon entropy threshold + keyword context), emails, phone numbers, credit cards (Luhn-validated), SSN/Aadhaar/PAN.
  - **Consistent per-run reversible placeholder tokens** (`<SECRET:AWS_KEY_1>`, `<PII:EMAIL_1>`) so multi-turn diffs, tool-call tracking, and RL training remain coherent while zero raw secrets ever touch disk or exports!
  - Redaction audit table (`redaction_events`) recording rule type, count, run/step ID (never storing the raw secret!).
- **Verification Gate:** Adversarial test suite with 25+ secret/PII patterns + clean-code false-positive suite (zero false positives on hashes, UUIDs, git SHAs, normal code).

#### **Phase 2.2: Hybrid BM25 + Semantic Vector Search (`RRF`) & Multi-Format Importers**
- **Hybrid Retrieval (`search.rs`):**
  - Built-in pure-Rust quantized dense embedding generator (character n-gram + token-hash projection into normalized `f32`/`i8` vectors — works 100% offline with zero API keys!) **PLUS** support for storing arbitrary external embeddings (`embedding: Vec<f32>`).
  - Exact cosine similarity scan + SQLite FTS5 BM25 fused via **Reciprocal Rank Fusion (`RRF`, `k=60`)** exposed via REST (`/api/v1/search/hybrid`), ATQL (`HYBRID SEARCH`), CLI, and MCP!
- **Multi-Format Importers (`importers.rs`):**
  - **OpenTelemetry (`POST /v1/traces` OTLP JSON):** Full mapping of `gen_ai.*` semantic conventions (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.*`, tool spans, parent-child span links).
  - **Harbor / Inspect `.eval` / ATIF / Generic JSONL:** Auto-detects format on `rolloutdb ingest <path-or-url>` (including `http(s)://` and `hf://datasets/<owner>/<repo>/...` public Hugging Face JSONL/Parquet streams!).
  - **Parquet round-trip importer:** Re-ingest exported `.parquet` files seamlessly.
- **Verification Gate:** Tests verifying hybrid RRF ranking beats pure BM25 on semantic paraphrases, OTLP `gen_ai.*` ingestion creates exact parent-child waterfalls, and Harbor/ATIF/Parquet imports round-trip cleanly.

#### **Phase 2.3: LangSmith+ Studio UI Upgrades (Diff, Divergence, Cache Health, Redaction & RL Exporter)**
Upgrade the embedded `ui/` with 3 dedicated power views:
1. **Side-by-Side Diff & Divergence Lab:** Select any two runs (or click *"Compare with Passing Run"* from a failed trace) → color-coded LCS step alignment (`EQUAL`/`MODIFIED`/`INSERT`/`DELETE`), exact divergence step callout, tool-arg diff, and **Failure Clustering (`Top Errors`)** cohort table.
2. **Cache Health & Storage Analytics:** Visual **Merkle Prefix Dedup** breakdown (Raw vs. Deduped vs. Zstd bytes + savings %), **Cache-Bust Breakdown by Root Cause** (`system_prompt_changed`, `tool_schema_reordered`, `timestamp_injected`, `history_mutated`), total dollars wasted, and **Secret/PII Redaction Audit** panel.
3. **RLVR / Dataset Export Studio:** Interactive filter (dataset, min reward, `nonzero_variance` toggle, format: `GRPO JSONL`, `DPO Pairs`, `Apache Parquet`, `RLPack Binary`), live preview of exact `token_ids` + `loss_mask` coverage, and 1-click download.

#### **Phase 2.4: Zero-Dependency Python & TypeScript SDKs + Benchmarks + Final Polish**
- **Python SDK (`sdk/python/`):** Standard-library-only `rolloutdb` package (`RolloutDB`, `Session`, `ingest`, `sql`, `seq_match`, `hybrid_search`, `analyze_cache`, `diff`, `diverge`, `fork`, `export_grpo`, `export_dpo`, OpenAI client wrapper) + full `pytest` integration suite.
- **TypeScript SDK (`sdk/ts/`):** Zero-dep ESM/CJS typed client (`RolloutDBClient`) + Node test suite.
- **Reproducible Benchmark Suite (`benchmarks/`):** Measures on realistic 500–5,000 multi-turn agent trajectories:
  - Raw JSONL size vs. RolloutDB Merkle-DAG + Zstd size (`X.X×` compression ratio)
  - Ingest throughput (steps/sec)
  - Query latency (`SQL`, `SEQ_MATCH`, `ANALYZE CACHE`, `HYBRID RRF`, `DIFF`, `FORK`)
  - Exact token-ID round-trip fidelity (0 drift)
- **Complete `README.md`** with real measured benchmark numbers, architecture diagram, quickstart, CLI/Proxy/MCP/SDK docs, and screenshots.
- **v2 End-to-End Test & Release Gate:** Full Rust + Python SDK + TS SDK + live proxy + OTLP + redactor + benchmark + browser visual audit of all 6 UI views → tag & push **`v2.0.0`**!
