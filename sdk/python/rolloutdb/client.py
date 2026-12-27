"""Zero-dependency HTTP client & trajectory session recorder for RolloutDB."""

from __future__ import annotations

import http.client
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Sequence, Union

logger = logging.getLogger(__name__)


class RolloutDBError(RuntimeError):
    """Raised when the RolloutDB server returns a non-2xx response or invalid payload."""

    def __init__(self, status: int, message: str, body: Optional[str] = None) -> None:
        super().__init__(f"RolloutDB HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.body = body


class RolloutDB:
    """Zero-dependency client for RolloutDB REST, ATQL, Hybrid RRF, Forensics & Export APIs."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8787",
        timeout: float = 30.0,
        redact_mode: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.redact_mode = redact_mode

    @property
    def openai_base_url(self) -> str:
        """Drop-in `base_url` for the OpenAI Python SDK (`OpenAI(base_url=db.openai_base_url)`)."""
        return f"{self.base_url}/v1"

    @property
    def anthropic_base_url(self) -> str:
        """Drop-in `base_url` for the Anthropic Python SDK (`Anthropic(base_url=db.anthropic_base_url)`)."""
        return self.base_url

    @property
    def mcp_url(self) -> str:
        """Streamable HTTP MCP endpoint URL for Claude Code / Cursor / Codex."""
        return f"{self.base_url}/mcp"

    def _build_url(self, path: str, query: Optional[Dict[str, Any]] = None) -> str:
        url = f"{self.base_url}{path}"
        if query:
            pairs = [(k, str(v)) for k, v in query.items() if v is not None and str(v) != ""]
            if pairs:
                url = f"{url}?{urllib.parse.urlencode(pairs)}"
        return url

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        query: Optional[Dict[str, Any]] = None,
        payload: Any = None,
        headers: Optional[Dict[str, str]] = None,
        redact_mode: Optional[str] = None,
    ) -> bytes:
        url = self._build_url(path, query)
        req_headers: Dict[str, str] = {"Accept": "application/json"}
        eff_redact = redact_mode if redact_mode is not None else self.redact_mode
        if eff_redact is not None:
            req_headers["x-rolloutdb-redact"] = eff_redact
        if headers:
            req_headers.update(headers)

        data: Optional[bytes] = None
        if payload is not None:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            req_headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            msg = raw.strip() or str(exc.reason or f"HTTP {exc.code}")
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        err = parsed.get("error")
                        if isinstance(err, dict) and err.get("message"):
                            msg = str(err["message"])
                        elif err:
                            msg = str(err)
                except Exception:
                    pass
            raise RolloutDBError(exc.code, msg, raw) from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            reason = getattr(exc, "reason", None) or str(exc) or exc.__class__.__name__
            raise RolloutDBError(0, f"Transport error: {reason}") from exc

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        query: Optional[Dict[str, Any]] = None,
        payload: Any = None,
        headers: Optional[Dict[str, str]] = None,
        redact_mode: Optional[str] = None,
    ) -> Any:
        raw = self._request_raw(
            method,
            path,
            query=query,
            payload=payload,
            headers=headers,
            redact_mode=redact_mode,
        )
        if not raw:
            return None
        text = raw.decode("utf-8", errors="replace")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RolloutDBError(200, f"Invalid JSON response: {exc}", text) from exc

    # ---------- Core CRUD & Telemetry ----------

    def health(self) -> Dict[str, Any]:
        return self._request_json("GET", "/health")

    def stats(self) -> Dict[str, Any]:
        return self._request_json("GET", "/api/v1/stats")

    def list_runs(
        self,
        *,
        project: Optional[str] = None,
        dataset: Optional[str] = None,
        task_id: Optional[str] = None,
        status: Optional[str] = None,
        model: Optional[str] = None,
        tool: Optional[str] = None,
        min_reward: Optional[float] = None,
        max_reward: Optional[float] = None,
        search: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        return self._request_json(
            "GET",
            "/api/v1/runs",
            query={
                "project": project,
                "dataset": dataset,
                "task_id": task_id,
                "status": status,
                "model": model,
                "tool": tool,
                "min_reward": min_reward,
                "max_reward": max_reward,
                "search": search,
                "limit": limit,
                "offset": offset,
            },
        )

    def get_run(self, run_id: str) -> Dict[str, Any]:
        return self._request_json("GET", f"/api/v1/runs/{urllib.parse.quote(run_id, safe='')}")

    def delete_run(self, run_id: str) -> Dict[str, Any]:
        return self._request_json("DELETE", f"/api/v1/runs/{urllib.parse.quote(run_id, safe='')}")

    def update_run(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        reward: Optional[float] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {}
        if status is not None:
            body["status"] = status
        if reward is not None:
            body["reward"] = reward
        return self._request_json(
            "PATCH",
            f"/api/v1/runs/{urllib.parse.quote(run_id, safe='')}",
            payload=body,
        )

    def ingest(
        self,
        runs: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
        *,
        redact_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Any = runs if isinstance(runs, dict) else list(runs)
        return self._request_json(
            "POST",
            "/api/v1/ingest",
            payload=payload,
            redact_mode=redact_mode,
        )

    def append_step(
        self,
        run_id: str,
        step: Dict[str, Any],
        *,
        project: Optional[str] = None,
        redact_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        body = dict(step)
        if project is not None:
            body["project"] = project
        elif not body.get("project"):
            body["project"] = "default"
        return self._request_json(
            "POST",
            f"/api/v1/runs/{urllib.parse.quote(run_id, safe='')}/steps",
            payload=body,
            redact_mode=redact_mode,
        )

    def add_eval(
        self,
        run_id: str,
        name: str,
        score: float,
        passed: bool,
        *,
        reason: Optional[str] = None,
        redact_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self._request_json(
            "POST",
            f"/api/v1/runs/{urllib.parse.quote(run_id, safe='')}/evals",
            payload={"name": name, "score": score, "passed": passed, "reason": reason},
            redact_mode=redact_mode,
        )

    # ---------- ATQL, Search & Forensics ----------

    def sql(self, query: str, *, max_rows: int = 500) -> Dict[str, Any]:
        return self._request_json(
            "POST", "/api/v1/query", payload={"query": query, "max_rows": max_rows}
        )

    def seq_match(self, pattern: str, *, limit: int = 100) -> Dict[str, Any]:
        return self._request_json(
            "GET", "/api/v1/seq-match", query={"pattern": pattern, "limit": limit}
        )

    def search_fts(self, query: str, *, limit: int = 50) -> Dict[str, Any]:
        return self._request_json(
            "GET", "/api/v1/search/fts", query={"q": query, "limit": limit}
        )

    def hybrid_search(
        self,
        query: str = "",
        *,
        limit: int = 30,
        embedding: Optional[Sequence[float]] = None,
        source: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Always use POST so empty queries and large embeddings work cleanly without URL limits
        body: Dict[str, Any] = {"query": query, "limit": limit}
        if embedding is not None:
            body["embedding"] = list(embedding)
        if source is not None:
            body["source"] = source
        return self._request_json("POST", "/api/v1/search/hybrid", payload=body)

    def upsert_embedding(
        self,
        span_id: str,
        embedding: Sequence[float],
        *,
        source: str = "external",
    ) -> Dict[str, Any]:
        return self._request_json(
            "POST",
            f"/api/v1/steps/{urllib.parse.quote(span_id, safe='')}/embedding",
            payload={"embedding": list(embedding), "source": source},
        )

    def analyze_cache(self, run_id: str) -> Dict[str, Any]:
        return self._request_json(
            "GET", f"/api/v1/runs/{urllib.parse.quote(run_id, safe='')}/cache"
        )

    def cache_summary(self) -> Dict[str, Any]:
        return self._request_json("GET", "/api/v1/cache/summary")

    def diff(self, run_a: str, run_b: str) -> Dict[str, Any]:
        return self._request_json("GET", "/api/v1/diff", query={"run_a": run_a, "run_b": run_b})

    def diverge(self, pass_id: str, fail_id: str) -> Dict[str, Any]:
        return self._request_json(
            "GET", "/api/v1/diverge", query={"pass": pass_id, "fail": fail_id}
        )

    def top_errors(
        self,
        *,
        dataset: Optional[str] = None,
        task_id: Optional[str] = None,
        limit: int = 25,
    ) -> Dict[str, Any]:
        return self._request_json(
            "GET",
            "/api/v1/top-errors",
            query={"dataset": dataset, "task_id": task_id, "limit": limit},
        )

    def fork(
        self,
        run_id: str,
        at_step: int,
        *,
        child_run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"at_step": int(at_step)}
        if child_run_id:
            body["child_run_id"] = child_run_id
        return self._request_json(
            "POST",
            f"/api/v1/runs/{urllib.parse.quote(run_id, safe='')}/fork",
            payload=body,
        )

    def redactions(
        self, *, run_id: Optional[str] = None, limit: int = 100
    ) -> Dict[str, Any]:
        return self._request_json(
            "GET", "/api/v1/redactions", query={"run_id": run_id, "limit": limit}
        )

    # ---------- RLVR & Columnar Exports ----------

    def export_preview(
        self,
        *,
        format: str = "grpo_jsonl",
        project: Optional[str] = None,
        dataset: Optional[str] = None,
        min_reward: Optional[float] = None,
        nonzero_variance_only: bool = False,
        require_token_ids: bool = False,
        min_margin: float = 0.2,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        return self._request_json(
            "POST",
            "/api/v1/export",
            payload={
                "format": format,
                "project": project,
                "dataset": dataset,
                "min_reward": min_reward,
                "nonzero_variance_only": nonzero_variance_only,
                "require_token_ids": require_token_ids,
                "min_margin": min_margin,
                "limit": limit,
                "preview": True,
            },
        )

    def export_bytes(
        self,
        *,
        format: str = "grpo_jsonl",
        project: Optional[str] = None,
        dataset: Optional[str] = None,
        min_reward: Optional[float] = None,
        nonzero_variance_only: bool = False,
        require_token_ids: bool = False,
        min_margin: float = 0.2,
        limit: Optional[int] = None,
    ) -> bytes:
        return self._request_raw(
            "POST",
            "/api/v1/export",
            payload={
                "format": format,
                "project": project,
                "dataset": dataset,
                "min_reward": min_reward,
                "nonzero_variance_only": nonzero_variance_only,
                "require_token_ids": require_token_ids,
                "min_margin": min_margin,
                "limit": limit,
                "preview": False,
            },
            headers={"Accept": "*/*"},
        )

    def export_grpo(
        self,
        *,
        project: Optional[str] = None,
        dataset: Optional[str] = None,
        min_reward: Optional[float] = None,
        nonzero_variance_only: bool = True,
        require_token_ids: bool = False,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        raw = self.export_bytes(
            format="grpo_jsonl",
            project=project,
            dataset=dataset,
            min_reward=min_reward,
            nonzero_variance_only=nonzero_variance_only,
            require_token_ids=require_token_ids,
            limit=limit,
        ).decode("utf-8")
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    def export_dpo(
        self,
        *,
        dataset: Optional[str] = None,
        min_margin: float = 0.2,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        raw = self.export_bytes(
            format="dpo_jsonl",
            dataset=dataset,
            min_margin=min_margin,
            limit=limit,
        ).decode("utf-8")
        return [json.loads(line) for line in raw.splitlines() if line.strip()]

    def session(
        self,
        *,
        project: str = "default",
        name: Optional[str] = None,
        dataset: Optional[str] = None,
        task_id: Optional[str] = None,
        model: Optional[str] = None,
        run_id: Optional[str] = None,
        redact_mode: Optional[str] = None,
    ) -> "Session":
        return Session(
            self,
            project=project,
            name=name,
            dataset=dataset,
            task_id=task_id,
            model=model,
            run_id=run_id,
            redact_mode=redact_mode,
        )


class Session:
    """Context manager for streaming multi-step agent trajectories into RolloutDB."""

    def __init__(
        self,
        client: RolloutDB,
        *,
        project: str = "default",
        name: Optional[str] = None,
        dataset: Optional[str] = None,
        task_id: Optional[str] = None,
        model: Optional[str] = None,
        run_id: Optional[str] = None,
        redact_mode: Optional[str] = None,
    ) -> None:
        self.client = client
        self.project = project
        self.name = name
        self.dataset = dataset
        self.task_id = task_id
        self.model = model
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self.redact_mode = redact_mode
        self._step_index = 0
        self._reward: Optional[float] = None
        self._explicit_status: Optional[str] = None

    def __enter__(self) -> "Session":
        self.client.ingest(
            {
                "run_id": self.run_id,
                "project": self.project,
                "dataset": self.dataset,
                "task_id": self.task_id,
                "name": self.name or self.run_id,
                "model": self.model,
                "status": "RUNNING",
                "steps": [],
            },
            redact_mode=self.redact_mode,
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        status = self._explicit_status or ("ERROR" if exc_type is not None else "OK")
        if exc_type is not None:
            # Never mask the caller's original exception if finalizing over HTTP fails
            try:
                self.client.update_run(self.run_id, status=status, reward=self._reward)
            except Exception as update_err:
                logger.warning(
                    "Failed to finalize RolloutDB session %s during exception unwind: %s",
                    self.run_id,
                    update_err,
                )
            return False
        self.client.update_run(self.run_id, status=status, reward=self._reward)
        return False

    def set_reward(self, reward: float, *, status: Optional[str] = None) -> None:
        self._reward = float(reward)
        if status is not None:
            self._explicit_status = status

    def llm_step(
        self,
        *,
        name: str = "llm.turn",
        model: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        input_messages: Optional[List[Dict[str, Any]]] = None,
        tools_schema: Any = None,
        output_text: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        cost_usd: float = 0.0,
        duration_ms: int = 0,
        token_ids: Optional[List[int]] = None,
        logprobs: Optional[List[float]] = None,
        loss_mask: Optional[List[bool]] = None,
        status: str = "OK",
        error_message: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        idx = self._step_index
        res = self.client.append_step(
            self.run_id,
            {
                "step_index": idx,
                "parent_span_id": parent_span_id,
                "kind": "LLM",
                "name": name,
                "status": status,
                "model": model or self.model,
                "input_messages": input_messages or [],
                "tools_schema": tools_schema,
                "output_text": output_text,
                "tool_calls": tool_calls or [],
                "error_message": error_message,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_tokens": cached_tokens,
                "cost_usd": cost_usd,
                "duration_ms": duration_ms,
                "token_ids": token_ids,
                "logprobs": logprobs,
                "loss_mask": loss_mask,
                "metadata": metadata or {},
            },
            project=self.project,
            redact_mode=self.redact_mode,
        )
        self._step_index += 1
        return str(res["span_id"])

    def tool_step(
        self,
        tool_name: str,
        *,
        parent_span_id: Optional[str] = None,
        input_text: Optional[str] = None,
        output_text: Optional[str] = None,
        status: str = "OK",
        error_message: Optional[str] = None,
        duration_ms: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        idx = self._step_index
        res = self.client.append_step(
            self.run_id,
            {
                "step_index": idx,
                "parent_span_id": parent_span_id,
                "kind": "TOOL",
                "name": tool_name,
                "tool_name": tool_name,
                "status": status,
                "input_text": input_text,
                "output_text": output_text,
                "error_message": error_message,
                "duration_ms": duration_ms,
                "metadata": metadata or {},
            },
            project=self.project,
            redact_mode=self.redact_mode,
        )
        self._step_index += 1
        return str(res["span_id"])
