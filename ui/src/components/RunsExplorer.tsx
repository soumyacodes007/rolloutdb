import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Flame,
  GitBranch,
  Play,
  Search,
  Sparkles,
  Wrench,
  X,
  XCircle,
} from 'lucide-react';
import { formatBytes, formatCost, formatDuration, formatTokens, runHybridSearch } from '../api';
import type { HybridSearchHit, RunSummary, SeqMatchResult, StatsResponse } from '../types';

interface RunsExplorerProps {
  stats: StatsResponse | null;
  runs: RunSummary[];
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
    label: '3x Bash Error Loop',
    pattern: 'TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)',
  },
  { label: 'LLM -> Pytest', pattern: 'LLM -> TOOL(pytest)' },
  { label: 'Edit -> Pytest Pass', pattern: 'TOOL(edit_file) >> TOOL(pytest, OK)' },
];

export function RunsExplorer({
  stats,
  runs,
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
    <div className="space-y-5">
      {/* KPI Header Strip */}
      <section aria-label="Fleet Key Metrics" className="grid grid-cols-2 gap-3 lg:grid-cols-6">
        <KpiCard
          label="Total Runs"
          value={st ? String(st.total_runs) : '—'}
          sub={st ? `${st.total_steps} spans` : ''}
          icon={<Cpu className="h-4 w-4 text-blue-600 dark:text-blue-400" />}
        />
        <KpiCard
          label="Pass Rate"
          value={st ? `${(st.pass_rate * 100).toFixed(1)}%` : '—'}
          sub={st ? `${st.error_run_count} error runs` : ''}
          accent={st && st.pass_rate >= 0.6 ? 'emerald' : 'red'}
          icon={<CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />}
        />
        <KpiCard
          label="P50 / P95 Latency"
          value={st ? formatDuration(st.p50_duration_ms) : '—'}
          sub={st ? `P95 ${formatDuration(st.p95_duration_ms)}` : ''}
          icon={<Clock className="h-4 w-4 text-slate-500 dark:text-slate-400" />}
        />
        <KpiCard
          label="Total Cost"
          value={st ? formatCost(st.total_cost_usd) : '—'}
          sub={st ? `${formatTokens(st.total_input_tokens + st.total_output_tokens)} tok` : ''}
          icon={<Database className="h-4 w-4 text-slate-500 dark:text-slate-400" />}
        />
        <KpiCard
          label="Merkle Dedup"
          value={st ? `${st.dedup_ratio.toFixed(1)}×` : '—'}
          sub={
            st
              ? `${st.total_compression_ratio.toFixed(1)}× w/ zstd (${formatBytes(st.compressed_block_bytes)})`
              : ''
          }
          accent="blue"
          icon={<GitBranch className="h-4 w-4 text-blue-600 dark:text-blue-400" />}
        />
        <KpiCard
          label="Cache Waste"
          value={ca ? formatCost(ca.total_wasted_cost_usd) : '—'}
          sub={
            ca ? `${ca.total_busts} busts • ${(ca.overall_cache_hit_rate * 100).toFixed(0)}% hit` : ''
          }
          accent={ca && ca.total_busts > 0 ? 'amber' : 'emerald'}
          icon={<Flame className="h-4 w-4 text-amber-600 dark:text-amber-400" />}
        />
      </section>

      {/* Filter + SEQ_MATCH Control Bar */}
      <section className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Search Mode Toggle (Filter vs Hybrid RRF) */}
          <div className="flex items-center rounded-lg border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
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
              className={`rounded-md px-2 py-1 text-xs font-medium transition ${
                !hybridMode
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                  : 'text-slate-500 hover:text-slate-900 dark:text-slate-400'
              }`}
            >
              Filter
            </button>
            <button
              type="button"
              aria-pressed={hybridMode}
              onClick={() => setHybridMode(true)}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition ${
                hybridMode
                  ? 'bg-blue-600 text-white shadow-xs'
                  : 'text-slate-500 hover:text-slate-900 dark:text-slate-400'
              }`}
            >
              <Sparkles className="h-3 w-3" /> Hybrid RRF
            </button>
          </div>

          {/* Full-text filter OR Hybrid BM25+Vector RRF Search */}
          {!hybridMode ? (
            <div className="relative min-w-[200px] flex-1">
              <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => onSearchChange(e.target.value)}
                placeholder="Search runs, task IDs, tool outputs, errors..."
                aria-label="Search traces"
                className="w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pr-3 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              />
            </div>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void triggerHybridSearch(hybridQuery);
              }}
              className="flex min-w-[240px] flex-1 items-center gap-2"
            >
              <div className="relative flex-1">
                <Sparkles className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-blue-500" />
                <input
                  type="search"
                  value={hybridQuery}
                  onChange={(e) => setHybridQuery(e.target.value)}
                  placeholder="Semantic + BM25 RRF search (e.g. 'network timeout retry', 'auth token expired')..."
                  aria-label="Hybrid RRF semantic search"
                  className="w-full rounded-lg border border-blue-300 bg-blue-50/30 py-1.5 pr-3 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none dark:border-blue-800 dark:bg-blue-950/30 dark:text-slate-100"
                />
              </div>
              <button
                type="submit"
                disabled={hybridLoading}
                className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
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
                    className="hidden rounded-md border border-blue-200 bg-blue-50/50 px-2 py-1 text-[11px] text-blue-700 hover:bg-blue-100 xl:inline-block dark:border-blue-900 dark:bg-blue-950/40 dark:text-blue-300"
                  >
                    {ex}
                  </button>
                )
              )}
            </form>
          )}

          {/* Project dropdown */}
          <select
            aria-label="Filter by project"
            value={projectFilter}
            onChange={(e) => onProjectChange(e.target.value)}
            className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            <option value="ALL">All Projects</option>
            {projects.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>

          {/* Status pills */}
          <div className="flex items-center rounded-lg border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800">
            {(['ALL', 'OK', 'ERROR', 'RUNNING'] as const).map((s) => (
              <button
                key={s}
                type="button"
                aria-pressed={statusFilter === s}
                onClick={() => onStatusChange(s)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  statusFilter === s
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                {s}
              </button>
            ))}
          </div>

          {/* Model dropdown */}
          <select
            aria-label="Filter by model"
            value={modelFilter}
            onChange={(e) => onModelChange(e.target.value)}
            className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
          >
            <option value="ALL">All Models</option>
            {models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>

          {/* Tool name filter */}
          <div className="relative w-40">
            <Wrench className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="search"
              value={toolFilter}
              onChange={(e) => onToolChange(e.target.value)}
              placeholder="Tool filter..."
              aria-label="Filter by tool name"
              className="w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pr-2 pl-8 font-mono text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
            />
          </div>
        </div>

        {/* Structural SEQ_MATCH Pattern Bar */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (seqPattern.trim()) onRunSeqMatch(seqPattern.trim());
          }}
          className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-2.5 dark:border-slate-800"
        >
          <span className="rounded bg-blue-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-blue-700 dark:bg-blue-950/60 dark:text-blue-300">
            SEQ_MATCH
          </span>
          <input
            type="text"
            value={seqPattern}
            onChange={(e) => onSeqPatternChange(e.target.value)}
            placeholder="e.g. TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)"
            aria-label="Structural trajectory sequence pattern"
            className="min-w-[260px] flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
          />
          <button
            type="submit"
            className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-3 py-1 text-xs font-medium text-white hover:bg-blue-700"
          >
            <Play className="h-3 w-3" /> Match
          </button>
          {seqMatches && (
            <button
              type="button"
              onClick={onClearSeqMatch}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              <X className="h-3 w-3" /> Clear ({displayedRuns.length}/{seqMatches.length} shown)
            </button>
          )}
          <div className="flex flex-wrap items-center gap-1.5">
            {SEQ_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => {
                  onSeqPatternChange(p.pattern);
                  onRunSeqMatch(p.pattern);
                }}
                className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] text-slate-600 hover:border-blue-300 hover:text-blue-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
              >
                {p.label}
              </button>
            ))}
          </div>
        </form>
        {seqError && (
          <p className="mt-2 text-xs text-red-600 dark:text-red-400" role="alert">
            {seqError}
          </p>
        )}
        {hybridError && (
          <p className="mt-2 text-xs text-red-600 dark:text-red-400" role="alert">
            Hybrid search failed: {hybridError}
          </p>
        )}
      </section>

      {/* Hybrid RRF Search Results Panel */}
      {hybridMode && hybridHits !== null && (
        <section className="overflow-hidden rounded-xl border border-blue-200 bg-white shadow-xs dark:border-blue-900/70 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-blue-100 bg-blue-50/60 px-4 py-2.5 dark:border-blue-900/60 dark:bg-blue-950/30">
            <span className="flex items-center gap-1.5 text-xs font-semibold text-blue-900 dark:text-blue-200">
              <Sparkles className="h-3.5 w-3.5 text-blue-600 dark:text-blue-400" />
              Hybrid BM25 + Vector RRF Results ({hybridHits.length} steps matched)
            </span>
            <button
              type="button"
              onClick={() => setHybridHits(null)}
              className="text-xs text-blue-700 hover:underline dark:text-blue-300"
            >
              Dismiss
            </button>
          </div>
          {hybridHits.length === 0 ? (
            <div className="p-5 text-center text-xs text-slate-500">
              No steps matched your hybrid query.
            </div>
          ) : (
            <div className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {hybridHits.map((hit) => (
                <button
                  key={hit.span_id}
                  type="button"
                  onClick={() => onSelectRun(hit.run_id)}
                  className="flex w-full items-start justify-between gap-4 px-4 py-2.5 text-left transition hover:bg-blue-50/50 dark:hover:bg-slate-800/60"
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-slate-900 dark:text-white">
                        {hit.run_name}
                      </span>
                      <span className="font-mono text-[10px] text-slate-400">
                        step #{hit.step_index} • {hit.tool_name ?? hit.name}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                          hit.matched_by === 'hybrid'
                            ? 'bg-violet-100 text-violet-800 dark:bg-violet-900/60 dark:text-violet-200'
                            : hit.matched_by === 'vector'
                              ? 'bg-blue-100 text-blue-800 dark:bg-blue-900/60 dark:text-blue-200'
                              : 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-200'
                        }`}
                      >
                        {hit.matched_by}
                      </span>
                    </div>
                    <div className="truncate font-mono text-[11px] text-slate-600 dark:text-slate-300">
                      {hit.snippet}
                    </div>
                  </div>
                  <div className="font-mono-num shrink-0 text-right text-[11px] text-slate-500 dark:text-slate-400">
                    <div className="font-semibold text-blue-600 dark:text-blue-400">
                      RRF {hit.rrf_score.toFixed(4)}
                    </div>
                    <div>cos {hit.vector_score.toFixed(3)}</div>
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Runs Table */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div
          tabIndex={0}
          role="region"
          aria-label="Agent trajectories table"
          className="overflow-x-auto"
        >
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/80 text-xs font-semibold tracking-wide text-slate-500 uppercase dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-400">
                <th scope="col" className="px-4 py-2.5">
                  Trace / Run
                </th>
                <th scope="col" className="px-3 py-2.5">
                  Task / Dataset
                </th>
                <th scope="col" className="px-3 py-2.5">
                  Model
                </th>
                <th scope="col" className="px-3 py-2.5">
                  Status
                </th>
                <th scope="col" aria-sort={ariaSort('reward')} className="px-3 py-2.5">
                  <SortButton
                    label="Reward"
                    active={sortKey === 'reward'}
                    asc={sortAsc}
                    onClick={() => toggleSort('reward')}
                  />
                </th>
                <th scope="col" aria-sort={ariaSort('step_count')} className="px-3 py-2.5">
                  <SortButton
                    label="Steps"
                    active={sortKey === 'step_count'}
                    asc={sortAsc}
                    onClick={() => toggleSort('step_count')}
                  />
                </th>
                <th scope="col" className="px-3 py-2.5">
                  Tokens (Cache %)
                </th>
                <th
                  scope="col"
                  aria-sort={ariaSort('total_cost_usd')}
                  className="px-3 py-2.5 text-right"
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
                  className="px-4 py-2.5 text-right"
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
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {loading && displayedRuns.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-10 text-center text-sm text-slate-500">
                    Loading trajectories...
                  </td>
                </tr>
              ) : displayedRuns.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-10 text-center text-sm text-slate-500">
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
                  return (
                    <tr
                      key={run.run_id}
                      onClick={() => onSelectRun(run.run_id)}
                      className="cursor-pointer transition hover:bg-blue-50/50 dark:hover:bg-slate-800/60"
                    >
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onSelectRun(run.run_id);
                            }}
                            className="rounded text-left font-medium text-slate-900 hover:text-blue-600 focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:outline-none dark:text-slate-100 dark:hover:text-blue-400"
                          >
                            {run.name}
                          </button>
                          {run.parent_run_id && (
                            <span className="inline-flex items-center gap-1 rounded-full bg-violet-50 px-2 py-0.5 font-mono text-[10px] font-medium text-violet-700 dark:bg-violet-950/60 dark:text-violet-300">
                              <GitBranch className="h-2.5 w-2.5" />
                              fork@{run.fork_step ?? 0}
                            </span>
                          )}
                        </div>
                        <div className="font-mono-num mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                          {run.run_id}
                        </div>
                        {seqHit && (
                          <div className="mt-1 font-mono text-[11px] text-blue-600 dark:text-blue-400">
                            Matched: {seqHit.matched_summary}
                          </div>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-xs">
                        <div className="font-medium text-slate-700 dark:text-slate-200">
                          {run.task_id ?? '—'}
                        </div>
                        <div className="text-[11px] text-slate-400">
                          {run.dataset ?? run.project}
                        </div>
                      </td>
                      <td className="px-3 py-2.5">
                        <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                          {run.model ?? '—'}
                        </span>
                      </td>
                      <td className="px-3 py-2.5">
                        <StatusPill status={run.status} />
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-xs">
                        {run.reward !== null ? (
                          <span
                            className={`rounded-md px-1.5 py-0.5 font-semibold ${
                              run.reward >= 0.5
                                ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300'
                                : 'bg-red-50 text-red-700 dark:bg-red-950/60 dark:text-red-300'
                            }`}
                          >
                            {run.reward.toFixed(2)}
                          </span>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-xs text-slate-700 dark:text-slate-300">
                        <span>{run.step_count}</span>
                        {run.error_count > 0 && (
                          <span className="ml-1.5 inline-flex items-center gap-0.5 rounded bg-red-50 px-1.5 py-0.5 text-[10px] font-medium text-red-700 dark:bg-red-950/60 dark:text-red-300">
                            <AlertTriangle className="h-2.5 w-2.5" />
                            {run.error_count}
                          </span>
                        )}
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-xs">
                        <div className="text-slate-700 dark:text-slate-200">
                          {formatTokens(run.total_input_tokens)} /{' '}
                          {formatTokens(run.total_output_tokens)}
                        </div>
                        <div
                          className={`text-[11px] ${
                            cachePct >= 50
                              ? 'text-emerald-600 dark:text-emerald-400'
                              : run.total_input_tokens > 0
                                ? 'text-amber-600 dark:text-amber-400'
                                : 'text-slate-400'
                          }`}
                        >
                          {cachePct}% cached
                        </div>
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-right text-xs text-slate-700 dark:text-slate-200">
                        {formatCost(run.total_cost_usd)}
                      </td>
                      <td className="font-mono-num px-4 py-2.5 text-right text-xs text-slate-600 dark:text-slate-300">
                        {formatDuration(run.total_duration_ms)}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function KpiCard({
  label,
  value,
  sub,
  icon,
  accent,
}: {
  label: string;
  value: string;
  sub: string;
  icon: React.ReactNode;
  accent?: 'blue' | 'emerald' | 'amber' | 'red';
}) {
  const accentCls =
    accent === 'emerald'
      ? 'text-emerald-700 dark:text-emerald-400'
      : accent === 'amber'
        ? 'text-amber-700 dark:text-amber-400'
        : accent === 'red'
          ? 'text-red-700 dark:text-red-400'
          : accent === 'blue'
            ? 'text-blue-700 dark:text-blue-400'
            : 'text-slate-900 dark:text-white';

  return (
    <div className="rounded-xl border border-slate-200 bg-white px-3.5 py-3 shadow-xs dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
        <span>{label}</span>
        {icon}
      </div>
      <div className={`font-mono-num mt-1 text-xl font-semibold tracking-tight ${accentCls}`}>
        {value}
      </div>
      <div className="font-mono-num mt-0.5 truncate text-[11px] text-slate-500 dark:text-slate-400">
        {sub}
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
      className="inline-flex items-center gap-1 hover:text-slate-900 dark:hover:text-white"
    >
      {label}
      {active ? (
        asc ? (
          <ArrowUp className="h-3 w-3 text-blue-600" />
        ) : (
          <ArrowDown className="h-3 w-3 text-blue-600" />
        )
      ) : (
        <ArrowUpDown className="h-3 w-3" />
      )}
    </button>
  );
}

export function StatusPill({ status }: { status: string }) {
  if (status === 'OK') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300">
        <CheckCircle2 className="h-3 w-3" /> OK
      </span>
    );
  }
  if (status === 'ERROR') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-red-50 px-2 py-0.5 text-[11px] font-semibold text-red-700 dark:bg-red-950/60 dark:text-red-300">
        <XCircle className="h-3 w-3" /> ERROR
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-blue-50 px-2 py-0.5 text-[11px] font-semibold text-blue-700 dark:bg-blue-950/60 dark:text-blue-300">
      {status}
    </span>
  );
}
