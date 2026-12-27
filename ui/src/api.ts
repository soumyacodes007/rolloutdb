import type {
  CacheAnalysisReport,
  ForkResult,
  QueryResult,
  RunDetail,
  RunSummary,
  SeqMatchResult,
  StatsResponse,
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
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function formatDuration(ms: number): string {
  const rounded = Math.round(ms);
  if (rounded < 1000) return `${rounded}ms`;
  if (rounded < 60_000) return `${(rounded / 1000).toFixed(2)}s`;
  return `${(rounded / 60_000).toFixed(1)}m`;
}

export function formatCost(usd: number): string {
  if (usd === 0) return '$0.00';
  if (usd < 0.01) return `$${usd.toFixed(4)}`;
  return `$${usd.toFixed(3)}`;
}

export function formatTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}
