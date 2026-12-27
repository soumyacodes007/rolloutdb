#!/usr/bin/env python3
"""Reproducible RolloutDB Benchmark Suite (zero external dependencies).

Measures real numbers on a GRPO G=10 shared-task workload (500 realistic 12-turn agent
trajectories = 6,000 steps, 96,000 exact RL tokens):
  1. Merkle-DAG Prefix Dedup + Zstd Compression vs. Raw JSONL & checkpointed SQLite DB size
  2. End-to-end HTTP batch ingest throughput (steps/sec, runs/sec)
  3. Query latencies (p50 / p95 ms): SQL, SEQ_MATCH, ANALYZE CACHE, HYBRID RRF, DIFF, FORK
  4. Zero-drift RLVR export fidelity verified across EVERY exported record (`token_ids`,
     `loss_mask`, `logprobs` fp16 tolerance, and binary `.rlpack` header)
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from rolloutdb import RolloutDB  # noqa: E402


# Realistic non-repetitive engineering system prompt (~2.5 KB)
SYSTEM_PROMPT = """You are an autonomous Staff Software Engineer operating inside a sandboxed Linux repository.
Follow strict verification discipline on every issue:
1. Reproduce the failing test or minimal bug trigger before editing any source file.
2. Inspect related modules, call sites, and invariants across the codebase to identify the true root cause rather than masking symptoms.
3. Prefer minimal, surgical, well-typed diffs that preserve backward compatibility and existing public contracts.
4. Keep tool calls deterministic and concise: avoid injecting volatile timestamps into system prompts or shuffling tool schemas between turns, which invalidates provider KV prompt caches.
5. Never hardcode credentials, tokens, or personal data in source code, fixtures, or commit messages.
6. Run the full targeted unit and integration test suites after every edit and verify exit status zero.
7. Check edge cases including concurrency, empty inputs, malformed payloads, integer boundaries, and cleanup on error paths.
8. Summarize the root cause, the exact files modified, and the verified test output clearly in your final response.

Repository conventions:
- Core storage uses content-addressed prefix blocks with deterministic canonical JSON serialization.
- Query parsers enforce strict read-only execution boundaries and bounded memory budgets.
- Telemetry pipelines preserve exact token IDs, logprobs, and assistant loss masks for offline GRPO/RLVR training without retokenization drift.
- Network and filesystem tools must validate paths, timeouts, and error codes explicitly before returning results.
"""

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": f"tool_{name}",
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Repository relative path"},
                    "query": {"type": "string", "description": "Command or pattern to execute"},
                    "timeout_s": {"type": "integer", "default": 30},
                },
                "required": ["path"],
            },
        },
    }
    for name, desc in [
        ("bash", "Execute a bounded shell command inside the isolated repository sandbox."),
        ("read_file", "Read exact line ranges from a workspace file with UTF-8 decoding."),
        ("edit_file", "Apply a verified search-and-replace edit to an existing source file."),
        ("grep_search", "Search repository files using literal or regex matching."),
        ("list_dir", "List files and subdirectories at a relative workspace path."),
        ("pytest", "Run Python unit or integration tests and return structured pass/fail output."),
        ("git_diff", "Inspect staged or unstaged unified diff hunks in the working tree."),
        ("git_status", "Check modified, untracked, and staged files in git."),
        ("apply_patch", "Apply a multi-file unified diff patch atomically."),
        ("inspect_ast", "Parse AST symbol definitions and call graphs for a module."),
        ("typecheck", "Run static type analysis across modified packages."),
        ("lint", "Check formatting and static lint diagnostics for changed files."),
    ]
]

REORDERED_TOOLS_SCHEMA = list(reversed(TOOLS_SCHEMA))


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def find_binary(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    exe = "rolloutdb.exe" if os.name == "nt" else "rolloutdb"
    for profile in ("release", "debug"):
        cand = ROOT / "target" / profile / exe
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "Could not locate rolloutdb binary in target/release or target/debug. Run `cargo build --release --bin rolloutdb`."
    )


def generate_trajectories(num_runs: int, turns_per_run: int) -> Tuple[List[Dict[str, Any]], int]:
    """Build realistic GRPO G=10 shared-task SWE trajectories with growing prefixes & exact RL tensors."""
    runs: List[Dict[str, Any]] = []
    expected_total_tokens = 0
    llm_turns = turns_per_run // 2
    num_tasks = max(1, num_runs // 10)

    for i in range(num_runs):
        task_idx = i % num_tasks
        attempt = i // num_tasks
        task_id = f"swe_task_{task_idx:03d}"
        is_fail = (i % 3 == 0)
        bust_ts = (i % 5 == 0)
        bust_tools = (i % 7 == 0)
        has_retry_loop = (i % 6 == 0)

        history: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Fix regression in `{task_id}` where connection pooling drops active sessions under load.",
            },
        ]
        steps: List[Dict[str, Any]] = []
        step_idx = 0

        for t in range(llm_turns):
            cur_messages = [dict(m) for m in history]
            if bust_ts and t == 2:
                cur_messages[0] = {
                    "role": "system",
                    "content": f"[ts=2026-12-27T09:{i % 60:02d}:{t:02d}Z]\n" + SYSTEM_PROMPT,
                }
            tools = REORDERED_TOOLS_SCHEMA if (bust_tools and t == 3) else TOOLS_SCHEMA
            tids = [1000 + ((i * 31 + t * 17 + k) % 32000) for k in range(32)]
            lps = [round(-0.05 - ((k % 10) * 0.02), 4) for k in range(32)]
            mask = [k >= 16 for k in range(32)]
            expected_total_tokens += len(tids)

            tool_name = (
                "bash"
                if (has_retry_loop and t < 3)
                else ("pytest" if t == llm_turns - 1 else "edit_file")
            )
            cached = 0 if ((bust_ts and t >= 2) or (bust_tools and t >= 3)) else max(0, (t * 420))
            in_tok = 900 + t * 480
            thought = (
                f"Attempt {attempt}, turn {t}: running `{tool_name}` on `src/{task_id}.py` "
                f"(hypothesis #{(i + t) % 7}) to isolate pool timeout."
            )

            steps.append(
                {
                    "step_index": step_idx,
                    "kind": "LLM",
                    "name": f"llm.turn_{t}",
                    "status": "OK",
                    "model": "qwen3-32b-coder" if i % 2 == 0 else "claude-sonnet-4",
                    "input_messages": cur_messages,
                    "tools_schema": tools,
                    "output_text": thought,
                    "tool_calls": [
                        {
                            "id": f"tc_{i}_{t}",
                            "name": tool_name,
                            "arguments": {"path": f"src/{task_id}.py", "turn": t, "attempt": attempt},
                        }
                    ],
                    "input_tokens": in_tok,
                    "output_tokens": 64,
                    "cached_tokens": cached,
                    "cost_usd": round(in_tok * 0.0000015 + 64 * 0.000006, 6),
                    "duration_ms": 180 + (t * 25),
                    "token_ids": tids,
                    "logprobs": lps,
                    "loss_mask": mask,
                }
            )
            step_idx += 1

            tool_failed = (has_retry_loop and t < 3) or (is_fail and t == llm_turns - 1)
            tool_out = (
                f"ECONNREFUSED socket unreachable on redis:6379 (attempt={attempt}, turn={t})"
                if tool_failed
                else f"14 passed in 0.{35 + (i % 50):02d}s for {task_id} (attempt={attempt})"
            )
            steps.append(
                {
                    "step_index": step_idx,
                    "kind": "TOOL",
                    "name": tool_name,
                    "tool_name": tool_name,
                    "status": "ERROR" if tool_failed else "OK",
                    "input_text": json.dumps({"path": f"src/{task_id}.py", "turn": t, "attempt": attempt}),
                    "output_text": tool_out,
                    "error_message": tool_out if tool_failed else None,
                    "duration_ms": 45 + (t * 10),
                }
            )
            step_idx += 1

            history.append({"role": "assistant", "content": thought})
            history.append({"role": "tool", "name": tool_name, "content": tool_out})

        runs.append(
            {
                "run_id": f"bench_run_{i:04d}",
                "project": "bench",
                "dataset": "swe-bench-500",
                "task_id": task_id,
                "name": f"{task_id}_attempt_{attempt}",
                "model": "qwen3-32b-coder" if i % 2 == 0 else "claude-sonnet-4",
                "status": "ERROR" if is_fail else "OK",
                "reward": 0.0 if is_fail else 1.0,
                "steps": steps,
            }
        )

    return runs, expected_total_tokens


def bench_latency(fn, iterations: int = 15) -> Tuple[float, float]:
    fn()
    samples = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    p50 = statistics.median(samples)
    p95 = samples[min(len(samples) - 1, int(len(samples) * 0.95))]
    return round(p50, 2), round(p95, 2)


def checkpoint_sqlite(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchall()
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="RolloutDB Reproducible Benchmark Suite")
    parser.add_argument("--runs", type=int, default=500, help="Number of trajectories (min 2, default: 500)")
    parser.add_argument("--turns", type=int, default=12, help="Steps per trajectory (even >= 6, default: 12)")
    parser.add_argument("--batch-size", type=int, default=25, help="HTTP ingest batch size")
    parser.add_argument("--binary", type=str, default=None, help="Path to rolloutdb binary")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if args.runs < 2:
        raise SystemExit("--runs must be >= 2")
    if args.turns < 6:
        raise SystemExit("--turns must be >= 6")

    binary = find_binary(args.binary)
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory(prefix="rolloutdb_bench_") as tmp:
        tmp_dir = Path(tmp)
        db_path = tmp_dir / "bench.db"
        stderr_log = tmp_dir / "server.stderr.log"

        runs, expected_tokens = generate_trajectories(args.runs, args.turns)
        total_steps = sum(len(r["steps"]) for r in runs)
        print(f"Generating {len(runs)} trajectories ({total_steps:,} steps, {expected_tokens:,} RL tokens)...")

        raw_jsonl_path = tmp_dir / "raw.jsonl"
        with raw_jsonl_path.open("w", encoding="utf-8") as f:
            for r in runs:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        raw_jsonl_bytes = raw_jsonl_path.stat().st_size

        stderr_fh = stderr_log.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                str(binary),
                "--db",
                str(db_path),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--redact",
                "off",
            ],
            stdout=subprocess.DEVNULL,
            stderr=stderr_fh,
        )
        try:
            client = RolloutDB(base_url, timeout=60.0)
            for _ in range(100):
                if proc.poll() is not None:
                    stderr_fh.flush()
                    raise RuntimeError(
                        f"RolloutDB exited prematurely ({proc.returncode}):\n{stderr_log.read_text(errors='replace')}"
                    )
                try:
                    if client.health().get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.1)
            else:
                stderr_fh.flush()
                raise RuntimeError(
                    f"RolloutDB failed healthcheck within 10s:\n{stderr_log.read_text(errors='replace')}"
                )

            # 1. Measure HTTP batch ingest throughput
            t0 = time.perf_counter()
            for start in range(0, len(runs), args.batch_size):
                client.ingest(runs[start : start + args.batch_size])
            ingest_sec = time.perf_counter() - t0
            steps_per_sec = total_steps / ingest_sec
            runs_per_sec = len(runs) / ingest_sec

            # Checkpoint SQLite WAL cleanly before measuring steady-state on-disk DB size
            checkpoint_sqlite(db_path)
            stats = client.stats()
            st = stats["storage"]
            db_bytes = sum(p.stat().st_size for p in tmp_dir.glob("bench.db*") if p.is_file())
            jsonl_vs_db_ratio = raw_jsonl_bytes / max(1, db_bytes)

            # 2. Measure Query Latencies
            sql_p50, sql_p95 = bench_latency(
                lambda: client.sql(
                    "SELECT model, COUNT(*) AS n, AVG(reward) AS pass_rate, SUM(total_cost_usd) AS cost "
                    "FROM runs GROUP BY model ORDER BY cost DESC"
                )
            )
            seq_p50, seq_p95 = bench_latency(
                lambda: client.seq_match(
                    "TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)", limit=200
                )
            )
            cache_p50, cache_p95 = bench_latency(lambda: client.analyze_cache("bench_run_0000"))
            hyb_p50, hyb_p95 = bench_latency(
                lambda: client.hybrid_search("network timeout retry", limit=20)
            )
            diff_p50, diff_p95 = bench_latency(
                lambda: client.diff("bench_run_0001", "bench_run_0000")
            )

            fork_counter = [0]

            def do_fork():
                fork_counter[0] += 1
                return client.fork(
                    "bench_run_0001", at_step=5, child_run_id=f"bench_fork_{fork_counter[0]}"
                )

            fork_p50, fork_p95 = bench_latency(do_fork, iterations=10)
            for k in range(1, fork_counter[0] + 1):
                client.delete_run(f"bench_fork_{k}")

            # 3. Verify Zero-Drift Exact RL Export across EVERY exported record!
            grpo_records = client.export_grpo(
                dataset="swe-bench-500", nonzero_variance_only=True, require_token_ids=True
            )
            orig_by_id = {r["run_id"]: r for r in runs}
            token_drift = 0
            mask_drift = 0
            max_lp_err = 0.0
            verified_tokens = 0

            for rec in grpo_records:
                orig = orig_by_id[rec["run_id"]]
                orig_tids = [tid for s in orig["steps"] if s.get("token_ids") for tid in s["token_ids"]]
                orig_mask = [m for s in orig["steps"] if s.get("loss_mask") for m in s["loss_mask"]]
                orig_lps = [lp for s in orig["steps"] if s.get("logprobs") for lp in s["logprobs"]]

                verified_tokens += len(orig_tids)
                token_drift += sum(1 for a, b in zip(rec["token_ids"], orig_tids) if a != b) + abs(
                    len(rec["token_ids"]) - len(orig_tids)
                )
                mask_drift += sum(1 for a, b in zip(rec["loss_mask"], orig_mask) if a != b) + abs(
                    len(rec["loss_mask"]) - len(orig_mask)
                )
                for a, b in zip(rec["logprobs"], orig_lps):
                    max_lp_err = max(max_lp_err, abs(a - b))

            assert token_drift == 0, f"Detected token_ids drift: {token_drift}"
            assert mask_drift == 0, f"Detected loss_mask drift: {mask_drift}"
            assert max_lp_err <= 1e-2, f"logprobs fp16 error exceeded tolerance: {max_lp_err}"

            rlpack_bytes = client.export_bytes(
                format="rlpack",
                dataset="swe-bench-500",
                nonzero_variance_only=True,
                require_token_ids=True,
            )
            assert rlpack_bytes[:4] == b"RLPK", "invalid rlpack header"

            results = {
                "runs": len(runs),
                "steps_per_run": total_steps // len(runs),
                "total_steps": total_steps,
                "raw_jsonl_bytes": raw_jsonl_bytes,
                "sqlite_total_bytes": db_bytes,
                "raw_message_bytes": st["raw_message_bytes"],
                "merkle_dedup_bytes": st["dedup_uncompressed_bytes"],
                "merkle_zstd_bytes": st["compressed_block_bytes"],
                "merkle_dedup_ratio": round(st["dedup_ratio"], 2),
                "merkle_total_compression_ratio": round(st["total_compression_ratio"], 2),
                "jsonl_vs_sqlite_ratio": round(jsonl_vs_db_ratio, 2),
                "ingest_seconds": round(ingest_sec, 2),
                "ingest_runs_per_sec": round(runs_per_sec, 1),
                "ingest_steps_per_sec": round(steps_per_sec, 1),
                "latencies_ms": {
                    "sql_group_by": {"p50": sql_p50, "p95": sql_p95},
                    "seq_match_3x_error": {"p50": seq_p50, "p95": seq_p95},
                    "analyze_cache": {"p50": cache_p50, "p95": cache_p95},
                    "hybrid_rrf": {"p50": hyb_p50, "p95": hyb_p95},
                    "lcs_diff": {"p50": diff_p50, "p95": diff_p95},
                    "cow_fork": {"p50": fork_p50, "p95": fork_p95},
                },
                "grpo_exported_records": len(grpo_records),
                "grpo_verified_tokens": verified_tokens,
                "expected_total_tokens": expected_tokens,
                "token_drift": token_drift,
                "mask_drift": mask_drift,
                "max_logprob_fp16_err": round(max_lp_err, 6),
                "rlpack_bytes": len(rlpack_bytes),
            }

            mib = 1024 * 1024
            kib = 1024
            print("\n=== RolloutDB Benchmark Results (MiB / KiB) ===")
            print(f"Dataset              : {len(runs)} trajectories × {total_steps // len(runs)} steps = {total_steps:,} steps")
            print(f"Raw JSONL Size       : {raw_jsonl_bytes / mib:.2f} MiB")
            print(f"Checkpointed SQLite  : {db_bytes / mib:.2f} MiB ({jsonl_vs_db_ratio:.2f}x smaller vs JSONL)")
            print(
                f"Merkle Prefix Store  : {st['raw_message_bytes'] / mib:.2f} MiB -> "
                f"{st['dedup_uncompressed_bytes'] / kib:.1f} KiB ({st['dedup_ratio']:.1f}x dedup) -> "
                f"{st['compressed_block_bytes'] / kib:.1f} KiB ({st['total_compression_ratio']:.1f}x w/ Zstd)"
            )
            print(f"HTTP Ingest Speed    : {steps_per_sec:,.0f} steps/sec ({runs_per_sec:,.1f} runs/sec in {ingest_sec:.2f}s)")
            print(f"SQL GROUP BY         : p50 {sql_p50:.2f} ms | p95 {sql_p95:.2f} ms")
            print(f"SEQ_MATCH (3x Err)   : p50 {seq_p50:.2f} ms | p95 {seq_p95:.2f} ms")
            print(f"ANALYZE CACHE        : p50 {cache_p50:.2f} ms | p95 {cache_p95:.2f} ms")
            print(f"HYBRID RRF Search    : p50 {hyb_p50:.2f} ms | p95 {hyb_p95:.2f} ms")
            print(f"LCS Trajectory DIFF  : p50 {diff_p50:.2f} ms | p95 {diff_p95:.2f} ms")
            print(f"Zero-Copy CoW FORK   : p50 {fork_p50:.2f} ms | p95 {fork_p95:.2f} ms")
            print(
                f"Exact RL Verification: {token_drift} / {verified_tokens:,} token drift, "
                f"{mask_drift} mask drift, max fp16 lp err {max_lp_err:.5f} (RLPack: {len(rlpack_bytes)/kib:.1f} KiB)"
            )

            if args.json_out:
                Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            stderr_fh.close()


if __name__ == "__main__":
    main()
