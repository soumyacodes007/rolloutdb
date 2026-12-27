/**
 * Zero-dependency TypeScript/JavaScript SDK for RolloutDB (native `fetch`, ESM).
 */

export type RedactMode = 'off' | 'audit' | 'redact';
export type RunStatus = 'OK' | 'ERROR' | 'RUNNING' | 'UNKNOWN';
export type StepKind = 'AGENT' | 'LLM' | 'TOOL' | 'MCP' | 'RETRIEVER' | 'GUARDRAIL' | 'EVAL';
export type ExportFormat =
  | 'grpo_jsonl'
  | 'rlpack'
  | 'dpo_jsonl'
  | 'parquet_runs'
  | 'parquet_steps';

export interface ToolCall {
  id: string;
  name: string;
  arguments?: unknown;
}

export interface Message {
  role: string;
  content: string;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
}

export interface StepInput {
  span_id?: string;
  parent_span_id?: string;
  step_index: number;
  kind: StepKind;
  name: string;
  status?: RunStatus;
  model?: string;
  tool_name?: string;
  input_messages?: Message[];
  tools_schema?: unknown;
  input_text?: string;
  output_text?: string;
  tool_calls?: ToolCall[];
  error_message?: string;
  input_tokens?: number;
  output_tokens?: number;
  cached_tokens?: number;
  cost_usd?: number;
  duration_ms?: number;
  started_at?: string;
  token_ids?: number[];
  logprobs?: number[];
  loss_mask?: boolean[];
  metadata?: Record<string, unknown>;
}

export interface IngestRunRequest {
  run_id?: string;
  project?: string;
  dataset?: string;
  task_id?: string;
  name?: string;
  model?: string;
  status?: RunStatus;
  reward?: number;
  parent_run_id?: string;
  fork_step?: number;
  tags?: Record<string, string>;
  metadata?: Record<string, unknown>;
  started_at?: string;
  steps: StepInput[];
}

export interface ClientOptions {
  baseUrl?: string;
  redactMode?: RedactMode;
  timeoutMs?: number;
  fetch?: typeof globalThis.fetch;
}

export interface ExportOptions {
  format: ExportFormat;
  project?: string;
  dataset?: string;
  min_reward?: number;
  nonzero_variance_only?: boolean;
  require_token_ids?: boolean;
  min_margin?: number;
  limit?: number;
}

export interface StreamEvent {
  kind: string;
  run_id: string;
  summary: string;
  timestamp: string;
}

export interface StreamOptions {
  signal?: AbortSignal;
  onLagged?: (skipped: number) => void;
}

export class RolloutDBError extends Error {
  readonly status: number;
  readonly rawBody?: string;

  constructor(status: number, message: string, rawBody?: string) {
    super(`RolloutDB HTTP ${status}: ${message}`);
    this.name = 'RolloutDBError';
    this.status = status;
    this.rawBody = rawBody;
  }
}

export class RolloutDBClient {
  readonly baseUrl: string;
  readonly redactMode?: RedactMode;
  readonly timeoutMs: number;
  private readonly fetchImpl: typeof globalThis.fetch;

  constructor(options: ClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? 'http://127.0.0.1:8787').replace(/\/+$/, '');
    this.redactMode = options.redactMode;
    this.timeoutMs = options.timeoutMs ?? 30_000;
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  get openaiBaseUrl(): string {
    return `${this.baseUrl}/v1`;
  }

  get anthropicBaseUrl(): string {
    return this.baseUrl;
  }

  get mcpUrl(): string {
    return `${this.baseUrl}/mcp`;
  }

  private buildUrl(path: string, query?: Record<string, string | number | undefined>): string {
    const url = new URL(`${this.baseUrl}${path}`);
    if (query) {
      for (const [k, v] of Object.entries(query)) {
        if (v !== undefined && String(v).length > 0) {
          url.searchParams.set(k, String(v));
        }
      }
    }
    return url.toString();
  }

  private async requestWithTimeout<T>(
    method: string,
    path: string,
    consume: (res: Response) => Promise<T>,
    opts?: {
      query?: Record<string, string | number | undefined>;
      body?: unknown;
      redactMode?: RedactMode;
      accept?: string;
    }
  ): Promise<T> {
    const controller = new AbortController();
    let timedOut = false;
    let rejectTimeout: ((err: Error) => void) | null = null;
    const timeoutPromise = new Promise<never>((_resolve, reject) => {
      rejectTimeout = reject;
    });
    const timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
      rejectTimeout?.(new RolloutDBError(0, `Request timed out after ${this.timeoutMs}ms`));
    }, this.timeoutMs);

    const headers: Record<string, string> = {
      Accept: opts?.accept ?? 'application/json',
    };
    const effRedact = opts?.redactMode ?? this.redactMode;
    if (effRedact) headers['x-rolloutdb-redact'] = effRedact;

    let bodyStr: string | undefined;
    if (opts?.body !== undefined) {
      headers['Content-Type'] = 'application/json';
      bodyStr = JSON.stringify(opts.body);
    }

    let activeRes: Response | undefined;
    try {
      const res = await Promise.race([
        this.fetchImpl(this.buildUrl(path, opts?.query), {
          method,
          headers,
          body: bodyStr,
          signal: controller.signal,
        }),
        timeoutPromise,
      ]);
      activeRes = res;
      if (!res.ok) {
        const text = await Promise.race([res.text(), timeoutPromise]);
        let msg = text.trim() || `HTTP ${res.status}`;
        if (text) {
          try {
            const parsed = JSON.parse(text) as { error?: { message?: string } };
            if (parsed?.error?.message) msg = parsed.error.message;
          } catch {
            // keep text
          }
        }
        throw new RolloutDBError(res.status, msg, text);
      }
      return await Promise.race([consume(res), timeoutPromise]);
    } catch (err) {
      if (timedOut) {
        void activeRes?.body?.cancel().catch(() => {});
      }
      if (err instanceof RolloutDBError) throw err;
      if (timedOut) {
        throw new RolloutDBError(0, `Request timed out after ${this.timeoutMs}ms`);
      }
      throw new RolloutDBError(0, err instanceof Error ? err.message : String(err));
    } finally {
      clearTimeout(timer);
    }
  }

  private async requestJson<T = Record<string, unknown>>(
    method: string,
    path: string,
    opts?: {
      query?: Record<string, string | number | undefined>;
      body?: unknown;
      redactMode?: RedactMode;
    }
  ): Promise<T> {
    return this.requestWithTimeout(
      method,
      path,
      async (res) => {
        const text = await res.text();
        if (!text) return null as T;
        try {
          return JSON.parse(text) as T;
        } catch (e) {
          throw new RolloutDBError(
            res.status,
            `Invalid JSON response: ${e instanceof Error ? e.message : String(e)}`,
            text
          );
        }
      },
      opts
    );
  }

  health(): Promise<{ status: string; service: string; version: string }> {
    return this.requestJson('GET', '/health');
  }

  stats(): Promise<Record<string, unknown>> {
    return this.requestJson('GET', '/api/v1/stats');
  }

  listRuns(params?: {
    project?: string;
    dataset?: string;
    task_id?: string;
    status?: string;
    model?: string;
    tool?: string;
    min_reward?: number;
    max_reward?: number;
    search?: string;
    limit?: number;
    offset?: number;
  }): Promise<{ runs: Array<Record<string, unknown>>; count: number }> {
    return this.requestJson('GET', '/api/v1/runs', { query: params });
  }

  getRun(runId: string): Promise<Record<string, unknown>> {
    return this.requestJson('GET', `/api/v1/runs/${encodeURIComponent(runId)}`);
  }

  deleteRun(runId: string): Promise<{ deleted: boolean; run_id: string }> {
    return this.requestJson('DELETE', `/api/v1/runs/${encodeURIComponent(runId)}`);
  }

  updateRun(
    runId: string,
    patch: { status?: RunStatus; reward?: number }
  ): Promise<{ updated: boolean; run_id: string }> {
    return this.requestJson('PATCH', `/api/v1/runs/${encodeURIComponent(runId)}`, { body: patch });
  }

  ingest(
    runs: IngestRunRequest | IngestRunRequest[],
    redactMode?: RedactMode
  ): Promise<Record<string, unknown>> {
    return this.requestJson('POST', '/api/v1/ingest', { body: runs, redactMode });
  }

  appendStep(
    runId: string,
    step: StepInput & { project?: string },
    redactMode?: RedactMode
  ): Promise<{ span_id: string; run_id: string }> {
    return this.requestJson('POST', `/api/v1/runs/${encodeURIComponent(runId)}/steps`, {
      body: { project: 'default', ...step },
      redactMode,
    });
  }

  addEval(
    runId: string,
    ev: { name: string; score: number; passed: boolean; reason?: string },
    redactMode?: RedactMode
  ): Promise<Record<string, unknown>> {
    return this.requestJson('POST', `/api/v1/runs/${encodeURIComponent(runId)}/evals`, {
      body: ev,
      redactMode,
    });
  }

  query(query: string, maxRows = 500): Promise<Record<string, unknown>> {
    return this.requestJson('POST', '/api/v1/query', { body: { query, max_rows: maxRows } });
  }

  seqMatch(pattern: string, limit = 100): Promise<{ matches: unknown[]; count: number }> {
    return this.requestJson('GET', '/api/v1/seq-match', { query: { pattern, limit } });
  }

  searchFts(q: string, limit = 50): Promise<{ hits: unknown[]; count: number }> {
    return this.requestJson('GET', '/api/v1/search/fts', { query: { q, limit } });
  }

  hybridSearch(params: {
    query?: string;
    limit?: number;
    embedding?: number[];
    source?: string;
  } = {}): Promise<{ hits: Array<Record<string, unknown>>; count: number; fusion: string }> {
    // Always POST so empty queries and large embeddings work cleanly without URL limits
    return this.requestJson('POST', '/api/v1/search/hybrid', {
      body: {
        query: params.query ?? '',
        limit: params.limit ?? 30,
        embedding: params.embedding,
        source: params.source,
      },
    });
  }

  upsertEmbedding(
    spanId: string,
    embedding: number[],
    source = 'external'
  ): Promise<{ span_id: string; stored: boolean }> {
    return this.requestJson('POST', `/api/v1/steps/${encodeURIComponent(spanId)}/embedding`, {
      body: { embedding, source },
    });
  }

  analyzeCache(runId: string): Promise<Record<string, unknown>> {
    return this.requestJson('GET', `/api/v1/runs/${encodeURIComponent(runId)}/cache`);
  }

  cacheSummary(): Promise<Record<string, unknown>> {
    return this.requestJson('GET', '/api/v1/cache/summary');
  }

  diff(runA: string, runB: string): Promise<Record<string, unknown>> {
    return this.requestJson('GET', '/api/v1/diff', { query: { run_a: runA, run_b: runB } });
  }

  diverge(passId: string, failId: string): Promise<Record<string, unknown>> {
    return this.requestJson('GET', '/api/v1/diverge', { query: { pass: passId, fail: failId } });
  }

  topErrors(params?: {
    dataset?: string;
    task_id?: string;
    limit?: number;
  }): Promise<{ clusters: unknown[]; count: number }> {
    return this.requestJson('GET', '/api/v1/top-errors', { query: params });
  }

  fork(
    runId: string,
    atStep: number,
    childRunId?: string
  ): Promise<Record<string, unknown>> {
    return this.requestJson('POST', `/api/v1/runs/${encodeURIComponent(runId)}/fork`, {
      body: { at_step: atStep, child_run_id: childRunId },
    });
  }

  redactions(params?: { run_id?: string; limit?: number }): Promise<Record<string, unknown>> {
    return this.requestJson('GET', '/api/v1/redactions', { query: params });
  }

  exportPreview(opts: ExportOptions): Promise<Record<string, unknown>> {
    return this.requestJson('POST', '/api/v1/export', { body: { ...opts, preview: true } });
  }

  async exportBytes(opts: ExportOptions): Promise<Uint8Array> {
    return this.requestWithTimeout(
      'POST',
      '/api/v1/export',
      async (res) => new Uint8Array(await res.arrayBuffer()),
      { body: { ...opts, preview: false }, accept: '*/*' }
    );
  }

  async exportGrpo(
    opts?: Omit<ExportOptions, 'format'>
  ): Promise<Array<Record<string, unknown>>> {
    const bytes = await this.exportBytes({
      format: 'grpo_jsonl',
      nonzero_variance_only: true,
      ...opts,
    });
    const text = new TextDecoder().decode(bytes);
    return text
      .split(/\r?\n/)
      .filter((l) => l.trim().length > 0)
      .map((l) => JSON.parse(l) as Record<string, unknown>);
  }

  async exportDpo(opts?: {
    dataset?: string;
    min_margin?: number;
    limit?: number;
  }): Promise<Array<Record<string, unknown>>> {
    const bytes = await this.exportBytes({
      format: 'dpo_jsonl',
      ...opts,
    });
    const text = new TextDecoder().decode(bytes);
    return text
      .split(/\r?\n/)
      .filter((l) => l.trim().length > 0)
      .map((l) => JSON.parse(l) as Record<string, unknown>);
  }

  /**
   * Stream live SSE trajectory events until `signal` is aborted or stream closes.
   * Handles both LF (`\n\n`) and CRLF (`\r\n\r\n`) frames, multi-line `data:` concatenation,
   * `lagged` events, EOF flush, and leak-free reader cancellation.
   */
  async streamEvents(
    onEvent: (event: StreamEvent) => void,
    options?: AbortSignal | StreamOptions
  ): Promise<void> {
    const opts: StreamOptions =
      options && typeof (options as AbortSignal).aborted === 'boolean'
        ? { signal: options as AbortSignal }
        : ((options as StreamOptions | undefined) ?? {});

    const res = await this.fetchImpl(this.buildUrl('/api/v1/stream'), {
      headers: { Accept: 'text/event-stream' },
      signal: opts.signal,
    });
    if (!res.ok || !res.body) {
      throw new RolloutDBError(res.status, 'Failed to open SSE stream');
    }

    const dispatchFrame = (frame: string) => {
      let eventType = '';
      const dataLines: string[] = [];
      for (const rawLine of frame.split('\n')) {
        if (!rawLine || rawLine.startsWith(':')) continue;
        if (rawLine.startsWith('event:')) {
          eventType = rawLine.slice(6).trim();
        } else if (rawLine.startsWith('data:')) {
          const val = rawLine.slice(5);
          dataLines.push(val.startsWith(' ') ? val.slice(1) : val);
        }
      }
      if (dataLines.length === 0) return;
      const payload = dataLines.join('\n').trim();
      if (!payload) return;
      try {
        const parsed = JSON.parse(payload) as Record<string, unknown>;
        if (eventType === 'lagged') {
          if (opts.onLagged && typeof parsed.skipped === 'number') {
            opts.onLagged(parsed.skipped);
          }
          return;
        }
        if (typeof parsed.kind === 'string' && typeof parsed.run_id === 'string') {
          onEvent(parsed as unknown as StreamEvent);
        }
      } catch {
        // ignore non-JSON frames
      }
    };

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let pendingCr = false;

    const appendChunk = (chunk: string) => {
      if (!chunk) return;
      let text = chunk;
      if (pendingCr) {
        text = '\r' + text;
        pendingCr = false;
      }
      if (text.endsWith('\r')) {
        pendingCr = true;
        text = text.slice(0, -1);
      }
      buffer += text.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
    };

    const drainFrames = () => {
      let sep = buffer.indexOf('\n\n');
      while (sep !== -1) {
        const frame = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        dispatchFrame(frame);
        sep = buffer.indexOf('\n\n');
      }
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        appendChunk(decoder.decode(value, { stream: true }));
        drainFrames();
      }
      appendChunk(decoder.decode());
      if (pendingCr) {
        buffer += '\n';
        pendingCr = false;
      }
      drainFrames();
      if (buffer.trim().length > 0) {
        dispatchFrame(buffer);
      }
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }
}
