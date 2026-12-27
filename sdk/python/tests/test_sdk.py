"""Integration tests for the zero-dependency RolloutDB Python SDK."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rolloutdb import RolloutDB, RolloutDBError


BASE_URL = os.environ.get("ROLLOUTDB_URL", "http://127.0.0.1:8788")


class RolloutDBSdkTest(unittest.TestCase):
    def setUp(self) -> None:
        self.db = RolloutDB(BASE_URL, timeout=15.0)
        self._created_runs: list[str] = []
        self.addCleanup(self._cleanup_runs)

    def _track(self, run_id: str) -> str:
        self._created_runs.append(run_id)
        return run_id

    def _cleanup_runs(self) -> None:
        for rid in reversed(self._created_runs):
            try:
                self.db.delete_run(rid)
            except Exception:
                pass

    def test_end_to_end_session_search_forensics_redact_and_exports(self) -> None:
        # 1. Health & Stats
        health = self.db.health()
        self.assertEqual(health["status"], "ok")
        stats = self.db.stats()
        self.assertIn("storage", stats)
        self.assertEqual(self.db.openai_base_url, f"{BASE_URL}/v1")

        # 2. Session context manager + redaction + special chars in run_id
        fake_email = "py-sdk-user@example.org"
        with self.db.session(
            project="py-sdk-test",
            dataset="sdk_bench",
            task_id="task_py_1",
            name="py_sdk_pass",
            model="qwen3-8b",
            run_id="py_sdk/pass#1",
            redact_mode="redact",
        ) as sess:
            pass_run_id = self._track(sess.run_id)
            span0 = sess.llm_step(
                input_messages=[
                    {"role": "system", "content": "You are a helpful coding agent."},
                    {"role": "user", "content": f"Fix redis timeout reported by {fake_email}"},
                ],
                output_text="Running pytest now.",
                input_tokens=120,
                output_tokens=24,
                cached_tokens=80,
                cost_usd=0.0012,
                duration_ms=210,
            )
            self.assertTrue(span0)
            sess.tool_step("pytest", input_text="pytest -q", output_text="12 passed", duration_ms=95)
            sess.set_reward(1.0)

        # Companion failing run with exact token_ids
        fail_run_id = self._track("py_sdk_fail_1")
        self.db.ingest(
            {
                "run_id": fail_run_id,
                "project": "py-sdk-test",
                "dataset": "sdk_bench",
                "task_id": "task_py_1",
                "name": "py_sdk_fail",
                "model": "qwen3-8b",
                "status": "ERROR",
                "reward": 0.0,
                "steps": [
                    {
                        "step_index": 0,
                        "kind": "LLM",
                        "name": "llm.turn",
                        "status": "OK",
                        "model": "qwen3-8b",
                        "input_messages": [
                            {"role": "system", "content": "You are a helpful coding agent."},
                            {"role": "user", "content": "Fix redis timeout"},
                        ],
                        "output_text": "Running bash retry",
                        "input_tokens": 120,
                        "output_tokens": 20,
                        "token_ids": [101, 202, 303, 404],
                        "logprobs": [-0.1, -0.2, -0.05, -0.3],
                        "loss_mask": [False, False, True, True],
                    },
                    {
                        "step_index": 1,
                        "kind": "TOOL",
                        "name": "bash",
                        "tool_name": "bash",
                        "status": "ERROR",
                        "error_message": "ECONNREFUSED socket unreachable redis:6379",
                    },
                ],
            }
        )

        # Verify redaction, audit, list_runs with reward bounds, and add_eval
        detail = self.db.get_run(pass_run_id)
        self.assertEqual(detail["run"]["status"], "OK")
        self.assertEqual(detail["run"]["reward"], 1.0)
        prompt_text = detail["steps"][0]["input_messages"][1]["content"]
        self.assertNotIn(fake_email, prompt_text)
        self.assertIn("<PII:EMAIL_1>", prompt_text)

        red_audit = self.db.redactions(run_id=pass_run_id)
        self.assertGreaterEqual(red_audit["total_matches"], 1)

        listed = self.db.list_runs(project="py-sdk-test", min_reward=0.5, max_reward=1.0)
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["runs"][0]["run_id"], pass_run_id)

        ev = self.db.add_eval(pass_run_id, "unit_pass", 1.0, True, reason="All 12 passed")
        self.assertEqual(ev["name"], "unit_pass")

        # Search: empty hybrid_search, semantic hybrid_search, FTS5, external embedding
        empty_hyb = self.db.hybrid_search("")
        self.assertEqual(empty_hyb["count"], 0)

        hyb = self.db.hybrid_search("network timeout retry", limit=10)
        self.assertGreaterEqual(hyb["count"], 1)

        fts = self.db.search_fts("ECONNREFUSED", limit=10)
        self.assertGreaterEqual(fts["count"], 1)

        self.db.upsert_embedding(span0, [0.5, 0.5, 0.5, 0.5], source="py_ext_4d")
        ext_hyb = self.db.hybrid_search("", limit=5, embedding=[0.5, 0.5, 0.5, 0.5], source="py_ext_4d")
        self.assertEqual(ext_hyb["hits"][0]["span_id"], span0)

        # SQL, SEQ_MATCH, Cache, Diff, Diverge, Top Errors, Fork
        sql_res = self.db.sql(f"SELECT run_id, status FROM runs WHERE run_id = '{pass_run_id}'")
        self.assertEqual(sql_res["row_count"], 1)

        seq_res = self.db.seq_match("LLM -> TOOL(pytest, OK)", limit=20)
        self.assertGreaterEqual(seq_res["count"], 1)

        cache_rep = self.db.analyze_cache(pass_run_id)
        self.assertEqual(cache_rep["run_id"], pass_run_id)
        self.assertIn("analyzed_runs", self.db.cache_summary())

        diff_res = self.db.diff(pass_run_id, fail_run_id)
        self.assertIsNotNone(diff_res["first_divergence_row"])

        div_res = self.db.diverge(pass_run_id, fail_run_id)
        self.assertEqual(div_res["pass_run_id"], pass_run_id)

        errs = self.db.top_errors(dataset="sdk_bench", limit=10)
        self.assertGreaterEqual(errs["count"], 1)

        fork_res = self.db.fork(pass_run_id, at_step=0)
        child_id = self._track(fork_res["fork"]["child_run_id"])
        self.assertTrue(child_id)

        # Exports (GRPO, DPO, Parquet preview)
        grpo = self.db.export_grpo(dataset="sdk_bench", nonzero_variance_only=True)
        self.assertEqual(len(grpo), 2)
        dpo = self.db.export_dpo(dataset="sdk_bench", min_margin=0.5)
        self.assertGreaterEqual(len(dpo), 1)
        pq_preview = self.db.export_preview(format="parquet_runs", dataset="sdk_bench")
        self.assertGreaterEqual(pq_preview["runs_count"], 2)

        # 404 -> RolloutDBError
        with self.assertRaises(RolloutDBError) as ctx:
            self.db.get_run("nonexistent_run_xyz_999")
        self.assertEqual(ctx.exception.status, 404)

    def test_session_exception_never_masked_by_update_failure(self) -> None:
        with self.assertRaises(ValueError):
            with self.db.session(project="py-sdk-test", run_id="py_sdk_err_unwind") as sess:
                self._track(sess.run_id)
                with mock.patch.object(
                    self.db, "update_run", side_effect=RolloutDBError(500, "down")
                ):
                    raise ValueError("original caller error")

        # Also check clean exception marks ERROR when server is healthy
        with self.assertRaises(RuntimeError):
            with self.db.session(project="py-sdk-test", run_id="py_sdk_err_status") as sess:
                self._track(sess.run_id)
                raise RuntimeError("boom")
        det = self.db.get_run("py_sdk_err_status")
        self.assertEqual(det["run"]["status"], "ERROR")


if __name__ == "__main__":
    unittest.main(verbosity=2)
