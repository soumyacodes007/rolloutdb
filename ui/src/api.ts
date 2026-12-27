import type {
  CacheAnalysisReport,
  ErrorCluster,
  ExportPreviewResponse,
  ExportRequestParams,
  ForkResult,
  HybridSearchHit,
  QueryResult,
  RedactionAuditSummary,
  RunDetail,
  RunSummary,
  SeqMatchResult,
  StatsResponse,
  TrajectoryDiff,
} from './types';

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body !== undefined && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(url, { ...init, headers });
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
  }
  if (!res.ok) {
    const errMsg =
      (parsed as { error?: { message?: string } })?.error?.message ??
      `Request failed with HTTP ${res.status}`;
    throw new Error(errMsg);
  }
  return parsed as T;
}

export async function fetchStats(): Promise<StatsResponse> {
  return apiJson<StatsResponse>('/api/v1/stats');
}

export async function fetchRuns(params: {
  status?: string;
  model?: string;
  search?: string;
  project?: string;
  tool?: string;
  limit?: number;
}): Promise<{ runs: RunSummary[]; count: number }> {
  const qs = new URLSearchParams();
  if (params.status && params.status !== 'ALL') qs.set('status', params.status);
  if (params.model && params.model !== 'ALL') qs.set('model', params.model);
  if (params.project && params.project !== 'ALL') qs.set('project', params.project);
  if (params.tool?.trim()) qs.set('tool', params.tool.trim());
  if (params.search?.trim()) qs.set('search', params.search.trim());
  qs.set('limit', String(params.limit ?? 200));
  return apiJson<{ runs: RunSummary[]; count: number }>(`/api/v1/runs?${qs.toString()}`);
}

export async function fetchRunDetail(runId: string): Promise<RunDetail> {
  return apiJson<RunDetail>(`/api/v1/runs/${encodeURIComponent(runId)}`);
}

export async function fetchRunCache(runId: string): Promise<CacheAnalysisReport> {
  return apiJson<CacheAnalysisReport>(`/api/v1/runs/${encodeURIComponent(runId)}/cache`);
}

export async function runSeqMatch(
  pattern: string,
  limit = 100
): Promise<{ matches: SeqMatchResult[]; count: number }> {
  const qs = new URLSearchParams({ pattern, limit: String(limit) });
  return apiJson<{ matches: SeqMatchResult[]; count: number }>(
    `/api/v1/seq-match?${qs.toString()}`
  );
}

export async function runHybridSearch(
  query: string,
  limit = 20
): Promise<{ hits: HybridSearchHit[]; count: number; fusion: string }> {
  const qs = new URLSearchParams({ q: query, limit: String(limit) });
  return apiJson<{ hits: HybridSearchHit[]; count: number; fusion: string }>(
    `/api/v1/search/hybrid?${qs.toString()}`
  );
}

export async function fetchDiff(runA: string, runB: string): Promise<TrajectoryDiff> {
  const qs = new URLSearchParams({ run_a: runA, run_b: runB });
  return apiJson<TrajectoryDiff>(`/api/v1/diff?${qs.toString()}`);
}

export async function fetchTopErrors(params?: {
  dataset?: string;
  task_id?: string;
  limit?: number;
}): Promise<{ clusters: ErrorCluster[]; count: number }> {
  const qs = new URLSearchParams();
  if (params?.dataset?.trim()) qs.set('dataset', params.dataset.trim());
  if (params?.task_id?.trim()) qs.set('task_id', params.task_id.trim());
  if (params?.limit) qs.set('limit', String(params.limit));
  return apiJson<{ clusters: ErrorCluster[]; count: number }>(
    `/api/v1/top-errors?${qs.toString()}`
  );
}

export async function fetchRedactions(
  runId?: string,
  limit = 100
): Promise<RedactionAuditSummary> {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (runId?.trim()) qs.set('run_id', runId.trim());
  return apiJson<RedactionAuditSummary>(`/api/v1/redactions?${qs.toString()}`);
}

export async function previewExport(
  params: ExportRequestParams
): Promise<ExportPreviewResponse> {
  return apiJson<ExportPreviewResponse>('/api/v1/export', {
    method: 'POST',
    body: JSON.stringify({ ...params, preview: true }),
  });
}

export async function downloadExport(
  params: ExportRequestParams
): Promise<{ blob: Blob; filename: string }> {
  const res = await fetch('/api/v1/export', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...params, preview: false }),
  });
  if (!res.ok) {
    const text = await res.text();
    let msg = `Export failed with HTTP ${res.status}`;
    try {
      const parsed = JSON.parse(text) as { error?: { message?: string } };
      if (parsed?.error?.message) msg = parsed.error.message;
    } catch {
      if (text) msg = `HTTP ${res.status}: ${text.slice(0, 200)}`;
    }
    throw new Error(msg);
  }
  const cd = res.headers.get('content-disposition') ?? '';
  const match = /filename="([^"]+)"/i.exec(cd);
  const fallbackNames: Record<string, string> = {
    grpo_jsonl: 'rolloutdb_grpo.jsonl',
    rlpack: 'rolloutdb_grpo.rlpack',
    dpo_jsonl: 'rolloutdb_dpo.jsonl',
    parquet_runs: 'rolloutdb_runs.parquet',
    parquet_steps: 'rolloutdb_steps.parquet',
  };
  const fallback = fallbackNames[params.format] ?? 'rolloutdb_export.bin';
  const rawName = match?.[1]?.split(/[/\\]/).pop()?.replace(/[^a-zA-Z0-9._-]/g, '_');
  const filename =
    rawName && rawName !== '.' && rawName !== '..' && rawName.length > 0 ? rawName : fallback;
  const blob = await res.blob();
  return { blob, filename };
}

export async function executeQuery(query: string, maxRows = 500): Promise<QueryResult> {
  return apiJson<QueryResult>('/api/v1/query', {
    method: 'POST',
    body: JSON.stringify({ query, max_rows: maxRows }),
  });
}

export async function forkRunAtStep(
  runId: string,
  atStep: number,
  childRunId?: string
): Promise<ForkResult> {
  return apiJson<ForkResult>(`/api/v1/runs/${encodeURIComponent(runId)}/fork`, {
    method: 'POST',
    body: JSON.stringify({
      at_step: atStep,
      child_run_id: childRunId?.trim() ? childRunId.trim() : undefined,
    }),
  });
}

export function formatBytes(bytes: number): string {
  const sign = bytes < 0 ? '-' : '';
  const abs = Math.abs(bytes);
  if (abs < 1024) return `${sign}${abs} B`;
  if (abs < 1024 * 1024) return `${sign}${(abs / 1024).toFixed(1)} KB`;
  if (abs < 1024 * 1024 * 1024) return `${sign}${(abs / (1024 * 1024)).toFixed(2)} MB`;
  return `${sign}${(abs / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function formatDuration(ms: number): string {
  const sign = ms < 0 ? '-' : '';
  const rounded = Math.round(Math.abs(ms));
  if (rounded < 1000) return `${sign}${rounded}ms`;
  if (rounded < 60_000) return `${sign}${(rounded / 1000).toFixed(2)}s`;
  return `${sign}${(rounded / 60_000).toFixed(1)}m`;
}

export function formatCost(usd: number): string {
  const sign = usd < 0 ? '-' : '';
  const abs = Math.abs(usd);
  if (abs === 0) return '$0.00';
  if (abs < 0.01) return `${sign}$${abs.toFixed(4)}`;
  return `${sign}$${abs.toFixed(3)}`;
}

export function formatTokens(n: number): string {
  const sign = n < 0 ? '-' : '';
  const abs = Math.abs(n);
  if (abs >= 1_000_000) return `${sign}${(abs / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `${sign}${(abs / 1_000).toFixed(1)}k`;
  return `${sign}${abs}`;
}
