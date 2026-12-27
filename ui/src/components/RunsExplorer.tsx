import { useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  GitBranch,
  Play,
  Search,
  Sparkles,
  Wrench,
  X,
} from 'lucide-react';
import { formatCost, formatDuration, formatTokens, runHybridSearch } from '../api';
import type { HybridSearchHit, RunSummary, SeqMatchResult, StatsResponse } from '../types';

interface RunsExplorerProps {
  stats: StatsResponse | null;
  runs: RunSummary[];
  selectedRunId: string | null;
  knownProjects: string[];
  knownModels: string[];
  loading: boolean;
  projectFilter: string;
  statusFilter: string;
  modelFilter: string;
  toolFilter: string;
  searchQuery: string;
  seqPattern: string;
  seqMatches: SeqMatchResult[] | null;
  seqError: string | null;
  onProjectChange: (p: string) => void;
  onStatusChange: (s: string) => void;
  onModelChange: (m: string) => void;
  onToolChange: (t: string) => void;
  onSearchChange: (q: string) => void;
  onSeqPatternChange: (p: string) => void;
  onRunSeqMatch: (pattern: string) => void;
  onClearSeqMatch: () => void;
  onSelectRun: (runId: string) => void;
}

type SortKey = 'created_at' | 'total_duration_ms' | 'total_cost_usd' | 'step_count' | 'reward';

const SEQ_PRESETS = [
  {
    label: '3× bash ERROR',
    pattern: 'TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)',
  },
  { label: 'LLM → pytest', pattern: 'LLM -> TOOL(pytest)' },
  { label: 'edit → pytest OK', pattern: 'TOOL(edit_file) >> TOOL(pytest, OK)' },
];

export function RunsExplorer({
  stats,
  runs,
  selectedRunId,
  knownProjects,
  knownModels,
  loading,
  projectFilter,
  statusFilter,
  modelFilter,
  toolFilter,
  searchQuery,
  seqPattern,
  seqMatches,
  seqError,
  onProjectChange,
  onStatusChange,
  onModelChange,
  onToolChange,
  onSearchChange,
  onSeqPatternChange,
  onRunSeqMatch,
  onClearSeqMatch,
  onSelectRun,
}: RunsExplorerProps) {
  const [sortKey, setSortKey] = useState<SortKey>('created_at');
  const [sortAsc, setSortAsc] = useState(false);

  const [hybridMode, setHybridMode] = useState(false);
  const [hybridQuery, setHybridQuery] = useState('');
  const [hybridHits, setHybridHits] = useState<HybridSearchHit[] | null>(null);
  const [hybridLoading, setHybridLoading] = useState(false);
  const [hybridError, setHybridError] = useState<string | null>(null);
  const hybridReqRef = useRef(0);

  const triggerHybridSearch = async (q: string) => {
    const reqId = ++hybridReqRef.current;
    const trimmed = q.trim();
    if (!trimmed) {
      setHybridHits(null);
      setHybridError(null);
      setHybridLoading(false);
      return;
    }
    setHybridLoading(true);
    setHybridError(null);
    try {
      const res = await runHybridSearch(trimmed, 15);
      if (reqId !== hybridReqRef.current) return;
      setHybridHits(res.hits);
    } catch (e) {
      if (reqId !== hybridReqRef.current) return;
      setHybridError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === hybridReqRef.current) setHybridLoading(false);
    }
  };

  const projects = useMemo(() => {
    const s = new Set(knownProjects);
    if (projectFilter !== 'ALL') s.add(projectFilter);
    return Array.from(s).sort();
  }, [knownProjects, projectFilter]);

  const models = useMemo(() => {
    const s = new Set(knownModels);
    if (modelFilter !== 'ALL') s.add(modelFilter);
    return Array.from(s).sort();
  }, [knownModels, modelFilter]);

  const seqMatchedMap = useMemo(() => {
    if (!seqMatches) return null;
    const map = new Map<string, SeqMatchResult>();
    for (const m of seqMatches) map.set(m.run_id, m);
    return map;
  }, [seqMatches]);

  const displayedRuns = useMemo(() => {
    const base = seqMatchedMap ? runs.filter((r) => seqMatchedMap.has(r.run_id)) : runs;
    return [...base].sort((a, b) => {
      let cmp = 0;
      if (sortKey === 'created_at') {
        cmp = a.created_at.localeCompare(b.created_at);
      } else if (sortKey === 'reward') {
        cmp = (a.reward ?? -Infinity) - (b.reward ?? -Infinity);
      } else {
        cmp = a[sortKey] - b[sortKey];
      }
      return sortAsc ? cmp : -cmp;
    });
  }, [runs, seqMatchedMap, sortKey, sortAsc]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc(!sortAsc);
    else {
      setSortKey(key);
      setSortAsc(false);
    }
  };

  const ariaSort = (key: SortKey): 'ascending' | 'descending' | 'none' =>
    sortKey === key ? (sortAsc ? 'ascending' : 'descending') : 'none';

  const st = stats?.storage;
  const ca = stats?.cache;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Compact Edge-to-Edge Telemetry Strip (No Floating Cards) */}
      <section
        aria-label="Fleet Key Metrics"
        className="grid shrink-0 grid-cols-3 divide-x divide-y divide-zinc-200 border-b border-zinc-200 bg-[var(--surface-subtle)] lg:grid-cols-6 lg:divide-y-0 dark:divide-zinc-800 dark:border-zinc-800"
      >
        <MetricCell
          label="Runs"
          value={st ? String(st.total_runs) : '—'}
          sub={st ? `${st.total_steps} spans` : ''}
        />
        <MetricCell
          label="Pass Rate"
          value={st ? `${(st.pass_rate * 100).toFixed(1)}%` : '—'}
          sub={st ? `${st.error_run_count} errors` : ''}
          tone={st && st.pass_rate >= 0.6 ? 'ok' : 'err'}
        />
        <MetricCell
          label="Latency P50"
          value={st ? formatDuration(st.p50_duration_ms) : '—'}
          sub={st ? `P95 ${formatDuration(st.p95_duration_ms)}` : ''}
        />
        <MetricCell
          label="Total Cost"
          value={st ? formatCost(st.total_cost_usd) : '—'}
          sub={st ? `${formatTokens(st.total_input_tokens + st.total_output_tokens)} tok` : ''}
        />
        <MetricCell
          label="Merkle Dedup"
          value={st ? `${st.dedup_ratio.toFixed(1)}×` : '—'}
          sub={st ? `${st.total_compression_ratio.toFixed(1)}× zstd` : ''}
          tone="teal"
        />
        <MetricCell
          label="Cache Waste"
          value={ca ? formatCost(ca.total_wasted_cost_usd) : '—'}
          sub={ca ? `${ca.total_busts} busts · ${(ca.overall_cache_hit_rate * 100).toFixed(0)}% hit` : ''}
          tone={ca && ca.total_busts > 0 ? 'warn' : 'ok'}
        />
      </section>

      {/* Integrated Flat Filter & Search Toolbar */}
      <section className="shrink-0 border-b border-zinc-200 bg-[var(--surface-canvas)] px-4 py-2 dark:border-zinc-800">
        <div className="flex flex-wrap items-center gap-2">
          {/* Segmented Mode: Filter vs Hybrid RRF */}
          <div className="inline-flex h-7 items-center rounded-md border border-zinc-200 bg-zinc-50 p-0.5 dark:border-zinc-800 dark:bg-zinc-900">
            <button
              type="button"
              aria-pressed={!hybridMode}
              onClick={() => {
                hybridReqRef.current += 1;
                setHybridMode(false);
                setHybridHits(null);
                setHybridError(null);
                setHybridLoading(false);
              }}
              className={`h-6 rounded px-2 text-[11.5px] font-medium transition-colors ${
                !hybridMode
                  ? 'bg-white text-zinc-900 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                  : 'text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200'
              }`}
            >
              Filter
            </button>
            <button
              type="button"
              aria-pressed={hybridMode}
              onClick={() => setHybridMode(true)}
              className={`inline-flex h-6 items-center gap-1 rounded px-2 text-[11.5px] font-medium transition-colors ${
                hybridMode
                  ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                  : 'text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200'
              }`}
            >
              <Sparkles className="h-3 w-3" /> Hybrid RRF
            </button>
          </div>

          {!hybridMode ? (
            <div className="relative min-w-[200px] flex-1">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => onSearchChange(e.target.value)}
                placeholder="Filter runs, task IDs, tool outputs, errors..."
                aria-label="Search traces"
                className="h-7 w-full rounded-md border border-zinc-200 bg-transparent pr-2.5 pl-8 text-xs text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-400 focus:outline-none dark:border-zinc-800 dark:text-zinc-100 dark:focus:border-zinc-600"
              />
            </div>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void triggerHybridSearch(hybridQuery);
              }}
              className="flex min-w-[240px] flex-1 items-center gap-1.5"
            >
              <div className="relative flex-1">
                <Sparkles className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-teal-600 dark:text-teal-400" />
                <input
                  type="search"
                  value={hybridQuery}
                  onChange={(e) => setHybridQuery(e.target.value)}
                  placeholder="Semantic + BM25 RRF query (e.g. 'network timeout retry')..."
                  aria-label="Hybrid RRF semantic search"
                  className="h-7 w-full rounded-md border border-teal-500/50 bg-transparent pr-2.5 pl-8 text-xs text-zinc-900 placeholder:text-zinc-400 focus:border-teal-600 focus:outline-none dark:border-teal-500/40 dark:text-zinc-100"
                />
              </div>
              <button
                type="submit"
                disabled={hybridLoading}
                className="h-7 rounded-md bg-zinc-900 px-2.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
              >
                {hybridLoading ? 'Searching...' : 'Search'}
              </button>
              {['network timeout retry', 'prompt cache bust', 'pytest assertion failure'].map(
                (ex) => (
                  <button
                    key={ex}
                    type="button"
                    onClick={() => {
                      setHybridQuery(ex);
                      void triggerHybridSearch(ex);
                    }}
                    className="hidden h-7 rounded-md border border-zinc-200 px-2 text-[11px] text-zinc-600 hover:bg-zinc-100 xl:inline-flex xl:items-center dark:border-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-900"
                  >
                    {ex}
                  </button>
                )
              )}
            </form>
          )}

          <select
            aria-label="Filter by project"
            value={projectFilter}
            onChange={(e) => onProjectChange(e.target.value)}
            className="h-7 rounded-md border border-zinc-200 bg-transparent px-2 text-xs text-zinc-700 focus:border-zinc-400 focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-200"
          >
            <option value="ALL">All Projects</option>
            {projects.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>

          <div className="inline-flex h-7 items-center rounded-md border border-zinc-200 bg-zinc-50 p-0.5 dark:border-zinc-800 dark:bg-zinc-900">
            {(['ALL', 'OK', 'ERROR', 'RUNNING'] as const).map((s) => (
              <button
                key={s}
                type="button"
                aria-pressed={statusFilter === s}
                onClick={() => onStatusChange(s)}
                className={`h-6 rounded px-2 text-[11px] font-medium transition-colors ${
                  statusFilter === s
                    ? 'bg-white text-zinc-900 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                    : 'text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200'
                }`}
              >
                {s}
              </button>
            ))}
          </div>

          <select
            aria-label="Filter by model"
            value={modelFilter}
            onChange={(e) => onModelChange(e.target.value)}
            className="h-7 rounded-md border border-zinc-200 bg-transparent px-2 text-xs text-zinc-700 focus:border-zinc-400 focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-200"
          >
            <option value="ALL">All Models</option>
            {models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>

          <div className="relative w-32">
            <Wrench className="pointer-events-none absolute top-1/2 left-2 h-3 w-3 -translate-y-1/2 text-zinc-400" />
            <input
              type="search"
              value={toolFilter}
              onChange={(e) => onToolChange(e.target.value)}
              placeholder="Tool..."
              aria-label="Filter by tool name"
              className="h-7 w-full rounded-md border border-zinc-200 bg-transparent pr-2 pl-6 font-mono text-[11.5px] text-zinc-800 placeholder:text-zinc-400 focus:border-zinc-400 focus:outline-none dark:border-zinc-800 dark:text-zinc-100"
            />
          </div>
        </div>

        {/* Structural SEQ_MATCH Bar */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (seqPattern.trim()) onRunSeqMatch(seqPattern.trim());
          }}
          className="mt-2 flex flex-wrap items-center gap-2 border-t border-zinc-100 pt-2 dark:border-zinc-800/80"
        >
          <span className="font-mono text-[10.5px] font-semibold tracking-wide text-teal-700 dark:text-teal-400">
            SEQ_MATCH
          </span>
          <input
            type="text"
            value={seqPattern}
            onChange={(e) => onSeqPatternChange(e.target.value)}
            placeholder="TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)"
            aria-label="Structural trajectory sequence pattern"
            className="h-6 min-w-[240px] flex-1 rounded border border-zinc-200 bg-zinc-50 px-2 font-mono text-[11.5px] text-zinc-900 placeholder:text-zinc-400 focus:border-zinc-400 focus:bg-white focus:outline-none dark:border-zinc-800 dark:bg-zinc-900/60 dark:text-zinc-100 dark:focus:bg-zinc-950"
          />
          <button
            type="submit"
            className="inline-flex h-6 items-center gap-1 rounded bg-zinc-900 px-2.5 text-[11px] font-medium text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
          >
            <Play className="h-2.5 w-2.5" /> Match
          </button>
          {seqMatches && (
            <button
              type="button"
              onClick={onClearSeqMatch}
              className="inline-flex h-6 items-center gap-1 rounded border border-zinc-200 px-2 text-[11px] text-zinc-600 hover:bg-zinc-100 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-900"
            >
              <X className="h-3 w-3" /> {displayedRuns.length}/{seqMatches.length}
            </button>
          )}
          <div className="flex flex-wrap items-center gap-1">
            {SEQ_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => {
                  onSeqPatternChange(p.pattern);
                  onRunSeqMatch(p.pattern);
                }}
                className="h-6 rounded border border-zinc-200 px-2 font-mono text-[10.5px] text-zinc-600 hover:border-zinc-300 hover:text-zinc-900 dark:border-zinc-800 dark:text-zinc-400 dark:hover:border-zinc-700 dark:hover:text-zinc-200"
              >
                {p.label}
              </button>
            ))}
          </div>
        </form>

        {seqError && (
          <p className="mt-1.5 text-xs text-red-600 dark:text-red-400" role="alert">
            {seqError}
          </p>
        )}
        {hybridError && (
          <p className="mt-1.5 text-xs text-red-600 dark:text-red-400" role="alert">
            Hybrid search failed: {hybridError}
          </p>
        )}
      </section>

      {/* Hybrid RRF Search Strip (Collapsible Drawer-Style Section) */}
      {hybridMode && hybridHits !== null && (
        <section className="max-h-60 shrink-0 overflow-y-auto border-b border-zinc-200 bg-[var(--surface-subtle)] dark:border-zinc-800">
          <div className="sticky top-0 flex items-center justify-between border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 py-1.5 dark:border-zinc-800">
            <span className="flex items-center gap-1.5 text-[11.5px] font-medium text-zinc-800 dark:text-zinc-200">
              <Sparkles className="h-3 w-3 text-teal-600 dark:text-teal-400" />
              Hybrid BM25 + Vector RRF Results ({hybridHits.length} steps matched)
            </span>
            <button
              type="button"
              onClick={() => setHybridHits(null)}
              className="text-[11px] text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
            >
              Dismiss
            </button>
          </div>
          {hybridHits.length === 0 ? (
            <div className="px-4 py-4 text-center text-xs text-zinc-500">
              No steps matched your hybrid query.
            </div>
          ) : (
            <div className="divide-y divide-zinc-200/70 dark:divide-zinc-800/70">
              {hybridHits.map((hit) => (
                <button
                  key={hit.span_id}
                  type="button"
                  onClick={() => onSelectRun(hit.run_id)}
                  className="flex w-full items-center justify-between gap-4 px-4 py-2 text-left transition-colors hover:bg-zinc-100/80 dark:hover:bg-zinc-800/50"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-medium text-zinc-900 dark:text-zinc-100">
                        {hit.run_name}
                      </span>
                      <span className="font-mono text-[10.5px] text-zinc-500 dark:text-zinc-400">
                        #{hit.step_index} · {hit.tool_name ?? hit.name}
                      </span>
                      <span className="rounded border border-zinc-200 px-1.5 py-0.2 font-mono text-[10px] text-teal-700 uppercase dark:border-zinc-700 dark:text-teal-400">
                        {hit.matched_by}
                      </span>
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                      {hit.snippet}
                    </div>
                  </div>
                  <div className="font-mono-num shrink-0 text-right text-[11px] text-zinc-500 dark:text-zinc-400">
                    <span className="font-medium text-zinc-900 dark:text-zinc-100">
                      RRF {hit.rrf_score.toFixed(4)}
                    </span>
                    <span className="ml-2">cos {hit.vector_score.toFixed(3)}</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Full-Bleed Dense LangSmith Runs Table */}
      <div
        tabIndex={0}
        role="region"
        aria-label="Agent trajectories table"
        className="min-h-0 flex-1 overflow-auto"
      >
        <table className="w-full border-collapse text-left text-[12.5px]">
          <thead className="sticky top-0 z-10 border-b border-zinc-200 bg-[var(--surface-subtle)] text-[11px] font-medium text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
            <tr>
              <th scope="col" className="py-2 pr-3 pl-4 font-medium">
                Name
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Dataset / Task
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Model
              </th>
              <th scope="col" aria-sort={ariaSort('reward')} className="px-3 py-2 font-medium">
                <SortButton
                  label="Reward"
                  active={sortKey === 'reward'}
                  asc={sortAsc}
                  onClick={() => toggleSort('reward')}
                />
              </th>
              <th scope="col" aria-sort={ariaSort('step_count')} className="px-3 py-2 font-medium">
                <SortButton
                  label="Spans"
                  active={sortKey === 'step_count'}
                  asc={sortAsc}
                  onClick={() => toggleSort('step_count')}
                />
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Tokens (Cache)
              </th>
              <th
                scope="col"
                aria-sort={ariaSort('total_cost_usd')}
                className="px-3 py-2 text-right font-medium"
              >
                <SortButton
                  label="Cost"
                  active={sortKey === 'total_cost_usd'}
                  asc={sortAsc}
                  onClick={() => toggleSort('total_cost_usd')}
                />
              </th>
              <th
                scope="col"
                aria-sort={ariaSort('total_duration_ms')}
                className="py-2 pr-4 pl-3 text-right font-medium"
              >
                <SortButton
                  label="Latency"
                  active={sortKey === 'total_duration_ms'}
                  asc={sortAsc}
                  onClick={() => toggleSort('total_duration_ms')}
                />
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/70">
            {loading && displayedRuns.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-4 py-12 text-center text-xs text-zinc-500">
                  Loading trajectories...
                </td>
              </tr>
            ) : displayedRuns.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-4 py-12 text-center text-xs text-zinc-500">
                  No trajectories match the current filters.
                </td>
              </tr>
            ) : (
              displayedRuns.map((run) => {
                const cachePct =
                  run.total_input_tokens > 0
                    ? Math.round((run.total_cached_tokens / run.total_input_tokens) * 100)
                    : 0;
                const seqHit = seqMatchedMap?.get(run.run_id);
                const isSelected = selectedRunId === run.run_id;
                return (
                  <tr
                    key={run.run_id}
                    onClick={() => onSelectRun(run.run_id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-teal-50/60 dark:bg-teal-950/25'
                        : 'hover:bg-zinc-50 dark:hover:bg-zinc-900/60'
                    }`}
                  >
                    <td
                      className={`py-2 pr-3 pl-4 ${
                        isSelected ? 'border-l-2 border-l-teal-600 dark:border-l-teal-400' : ''
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <StatusDot status={run.status} />
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectRun(run.run_id);
                          }}
                          className="truncate rounded text-left font-medium text-zinc-900 hover:underline focus-visible:ring-2 focus-visible:ring-teal-500 focus-visible:outline-none dark:text-zinc-100"
                        >
                          {run.name}
                        </button>
                        {run.parent_run_id && (
                          <span className="inline-flex shrink-0 items-center gap-0.5 rounded border border-zinc-200 px-1.5 py-0.2 font-mono text-[10px] text-zinc-600 dark:border-zinc-700 dark:text-zinc-400">
                            <GitBranch className="h-2.5 w-2.5" />@{run.fork_step ?? 0}
                          </span>
                        )}
                      </div>
                      <div className="font-mono-num mt-0.5 pl-3.5 text-[11px] text-zinc-500 dark:text-zinc-400">
                        {run.run_id}
                        {seqHit && (
                          <span className="ml-2 text-teal-700 dark:text-teal-400">
                            · {seqHit.matched_summary}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-2 text-xs">
                      <div className="text-zinc-800 dark:text-zinc-200">{run.task_id ?? '—'}</div>
                      <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
                        {run.dataset ?? run.project}
                      </div>
                    </td>
                    <td className="px-3 py-2">
                      <span className="font-mono text-[11px] text-zinc-600 dark:text-zinc-300">
                        {run.model ?? '—'}
                      </span>
                    </td>
                    <td className="font-mono-num px-3 py-2 text-xs">
                      {run.reward !== null ? (
                        <span
                          className={
                            run.reward >= 0.5
                              ? 'font-medium text-emerald-700 dark:text-emerald-400'
                              : 'font-medium text-red-600 dark:text-red-400'
                          }
                        >
                          {run.reward.toFixed(2)}
                        </span>
                      ) : (
                        <span className="text-zinc-400">—</span>
                      )}
                    </td>
                    <td className="font-mono-num px-3 py-2 text-xs text-zinc-700 dark:text-zinc-300">
                      <span>{run.step_count}</span>
                      {run.error_count > 0 && (
                        <span className="ml-1.5 text-[11px] text-red-600 dark:text-red-400">
                          ({run.error_count} err)
                        </span>
                      )}
                    </td>
                    <td className="font-mono-num px-3 py-2 text-xs">
                      <span className="text-zinc-700 dark:text-zinc-200">
                        {formatTokens(run.total_input_tokens)}→{formatTokens(run.total_output_tokens)}
                      </span>
                      <span
                        className={`ml-1.5 text-[11px] ${
                          cachePct >= 50
                            ? 'text-teal-700 dark:text-teal-400'
                            : run.total_input_tokens > 0
                              ? 'text-amber-600 dark:text-amber-400'
                              : 'text-zinc-400'
                        }`}
                      >
                        {cachePct}%
                      </span>
                    </td>
                    <td className="font-mono-num px-3 py-2 text-right text-xs text-zinc-700 dark:text-zinc-200">
                      {formatCost(run.total_cost_usd)}
                    </td>
                    <td className="font-mono-num py-2 pr-4 pl-3 text-right text-xs text-zinc-600 dark:text-zinc-300">
                      {formatDuration(run.total_duration_ms)}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function MetricCell({
  label,
  value,
  sub,
  tone,
}: {
  label: string;
  value: string;
  sub: string;
  tone?: 'ok' | 'err' | 'warn' | 'teal';
}) {
  const valCls =
    tone === 'ok'
      ? 'text-emerald-700 dark:text-emerald-400'
      : tone === 'err'
        ? 'text-red-600 dark:text-red-400'
        : tone === 'warn'
          ? 'text-amber-600 dark:text-amber-400'
          : tone === 'teal'
            ? 'text-teal-700 dark:text-teal-400'
            : 'text-zinc-900 dark:text-zinc-100';

  return (
    <div className="min-w-0 px-3.5 py-2">
      <div className="flex items-center justify-between gap-2">
        <span className="truncate text-[10.5px] font-medium whitespace-nowrap text-zinc-500 dark:text-zinc-400">
          {label}
        </span>
        <span className="font-mono-num truncate text-[10px] whitespace-nowrap text-zinc-500 dark:text-zinc-400">
          {sub}
        </span>
      </div>
      <div className={`font-mono-num mt-0.5 text-[14px] font-semibold tracking-tight ${valCls}`}>
        {value}
      </div>
    </div>
  );
}

function SortButton({
  label,
  active,
  asc,
  onClick,
}: {
  label: string;
  active: boolean;
  asc: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex items-center gap-1 hover:text-zinc-900 dark:hover:text-zinc-100"
    >
      {label}
      {active ? (
        asc ? (
          <ArrowUp className="h-3 w-3 text-teal-600 dark:text-teal-400" />
        ) : (
          <ArrowDown className="h-3 w-3 text-teal-600 dark:text-teal-400" />
        )
      ) : (
        <ArrowUpDown className="h-3 w-3 opacity-50" />
      )}
    </button>
  );
}

export function StatusDot({ status }: { status: string }) {
  const cls =
    status === 'OK'
      ? 'bg-emerald-500'
      : status === 'ERROR'
        ? 'bg-red-500'
        : 'bg-teal-500 animate-pulse';
  return (
    <span
      title={status}
      aria-label={`Status ${status}`}
      className={`inline-block h-1.5 w-1.5 shrink-0 rounded-full ${cls}`}
    />
  );
}

export function StatusPill({ status }: { status: string }) {
  const cls =
    status === 'OK'
      ? 'text-emerald-700 dark:text-emerald-400'
      : status === 'ERROR'
        ? 'text-red-600 dark:text-red-400'
        : 'text-teal-700 dark:text-teal-400';
  return (
    <span className={`inline-flex items-center gap-1.5 font-mono text-[11px] font-medium ${cls}`}>
      <StatusDot status={status} />
      {status}
    </span>
  );
}
