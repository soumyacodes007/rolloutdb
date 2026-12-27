import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Database,
  Download,
  Flame,
  GitCompare,
  Moon,
  Radio,
  RefreshCw,
  Sun,
  Terminal,
  X,
} from 'lucide-react';
import { fetchRuns, fetchStats, formatBytes, runSeqMatch } from './api';
import { AnalyticsView } from './components/AnalyticsView';
import { AtqlConsole } from './components/AtqlConsole';
import { DiffLab } from './components/DiffLab';
import { ExportStudio } from './components/ExportStudio';
import { RunsExplorer } from './components/RunsExplorer';
import { TraceDetail } from './components/TraceDetail';
import type { RunSummary, SeqMatchResult, StatsResponse } from './types';

type ViewMode = 'traces' | 'diff' | 'analytics' | 'export' | 'atql';

function readStoredTheme(): boolean {
  try {
    return typeof window !== 'undefined' && localStorage.getItem('rolloutdb-theme') === 'dark';
  } catch {
    return false;
  }
}

export default function App() {
  const [dark, setDark] = useState<boolean>(readStoredTheme);
  const [view, setView] = useState<ViewMode>('traces');
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [detailTab, setDetailTab] = useState<'messages' | 'cache'>('messages');
  const [comparePair, setComparePair] = useState<[string, string] | null>(null);

  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  // Unfiltered fleet catalog for DiffLab, ExportStudio, and Compare Run so Traces filters never hide sibling runs/datasets
  const [catalogRuns, setCatalogRuns] = useState<RunSummary[]>([]);
  const [knownModels, setKnownModels] = useState<string[]>([]);
  const [knownProjects, setKnownProjects] = useState<string[]>([]);
  const [refreshTick, setRefreshTick] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [sseConnected, setSseConnected] = useState(false);

  const [projectFilter, setProjectFilter] = useState('ALL');
  const [statusFilter, setStatusFilter] = useState('ALL');
  const [modelFilter, setModelFilter] = useState('ALL');
  const [toolFilter, setToolFilter] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [seqPattern, setSeqPattern] = useState('');
  const [seqMatches, setSeqMatches] = useState<SeqMatchResult[] | null>(null);
  const [seqError, setSeqError] = useState<string | null>(null);

  const refreshSeqRef = useRef(0);
  const seqMatchReqRef = useRef(0);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
    if (meta) meta.content = dark ? 'dark' : 'light';
    try {
      localStorage.setItem('rolloutdb-theme', dark ? 'dark' : 'light');
    } catch {
      // ignore storage errors in sandboxed contexts
    }
  }, [dark]);

  const refresh = useCallback(async () => {
    const reqId = ++refreshSeqRef.current;
    setLoading(true);
    try {
      const hasExplorerFilters =
        projectFilter !== 'ALL' ||
        statusFilter !== 'ALL' ||
        modelFilter !== 'ALL' ||
        toolFilter.trim() !== '' ||
        searchQuery.trim() !== '';

      const [st, filteredRes, catalogRes] = await Promise.all([
        fetchStats(),
        fetchRuns({
          project: projectFilter,
          status: statusFilter,
          model: modelFilter,
          tool: toolFilter,
          search: searchQuery,
          limit: 200,
        }),
        hasExplorerFilters ? fetchRuns({ limit: 500 }) : Promise.resolve(null),
      ]);
      if (reqId !== refreshSeqRef.current) return;
      const unfiltered = catalogRes ? catalogRes.runs : filteredRes.runs;
      setStats(st);
      setRuns(filteredRes.runs);
      setCatalogRuns(unfiltered);
      setRefreshTick((t) => t + 1);
      setLoadError(null);

      setKnownModels((prev) => {
        const s = new Set(prev);
        for (const run of unfiltered) if (run.model) s.add(run.model);
        return Array.from(s).sort();
      });
      setKnownProjects((prev) => {
        const s = new Set(prev);
        for (const run of unfiltered) if (run.project) s.add(run.project);
        return Array.from(s).sort();
      });
    } catch (e) {
      if (reqId !== refreshSeqRef.current) return;
      setLoadError(e instanceof Error ? e.message : String(e));
    } finally {
      if (reqId === refreshSeqRef.current) setLoading(false);
    }
  }, [projectFilter, statusFilter, modelFilter, toolFilter, searchQuery]);

  const refreshRef = useRef(refresh);
  useEffect(() => {
    refreshRef.current = refresh;
  }, [refresh]);

  useEffect(() => {
    const timer = setTimeout(() => {
      void refresh();
    }, 120);
    return () => clearTimeout(timer);
  }, [refresh]);

  // Persistent SSE connection mounted once with coalesced 250ms burst-safe refresh
  useEffect(() => {
    const es = new EventSource('/api/v1/stream');
    let debounceTimer: ReturnType<typeof setTimeout> | null = null;

    es.onopen = () => setSseConnected(true);
    es.onerror = () => setSseConnected(false);

    const scheduleRefresh = () => {
      if (debounceTimer) clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => {
        debounceTimer = null;
        void refreshRef.current();
      }, 250);
    };

    for (const ev of [
      'run_ingested',
      'step_appended',
      'run_forked',
      'run_deleted',
      'run_updated',
      'lagged',
    ]) {
      es.addEventListener(ev, scheduleRefresh);
    }

    return () => {
      if (debounceTimer) clearTimeout(debounceTimer);
      es.close();
    };
  }, []);

  const handleSeqMatch = async (pattern: string) => {
    const reqId = ++seqMatchReqRef.current;
    setSeqError(null);
    try {
      const res = await runSeqMatch(pattern);
      if (reqId !== seqMatchReqRef.current) return;
      setSeqMatches(res.matches);
    } catch (e) {
      if (reqId !== seqMatchReqRef.current) return;
      setSeqError(e instanceof Error ? e.message : String(e));
    }
  };

  const openRunDetail = (id: string, tab: 'messages' | 'cache' = 'messages') => {
    setDetailTab(tab);
    setView('traces');
    setSelectedRunId(id);
  };

  const openCompareForRun = (runId: string) => {
    const pool = catalogRuns.length > 0 ? catalogRuns : runs;
    const current = pool.find((r) => r.run_id === runId);
    const sibling =
      pool.find(
        (r) =>
          r.run_id !== runId &&
          current?.task_id &&
          r.task_id === current.task_id &&
          r.status !== current.status
      ) ?? pool.find((r) => r.run_id !== runId);
    if (sibling) {
      setComparePair(
        current?.status === 'OK' ? [runId, sibling.run_id] : [sibling.run_id, runId]
      );
    } else {
      setComparePair([runId, '']);
    }
    setSelectedRunId(null);
    setView('diff');
  };

  const navItems: Array<{ id: ViewMode; label: string; icon: typeof Activity }> = [
    { id: 'traces', label: 'Traces & Runs', icon: Activity },
    { id: 'diff', label: 'Diff & Errors', icon: GitCompare },
    { id: 'analytics', label: 'Cache & Redaction', icon: Flame },
    { id: 'export', label: 'RLVR Export Studio', icon: Download },
    { id: 'atql', label: 'ATQL SQL Console', icon: Terminal },
  ];

  return (
    <div className="flex min-h-screen bg-[var(--surface-canvas)] text-[var(--ink-primary)]">
      {/* Left Navigation Sidebar */}
      <aside className="sticky top-0 flex h-screen w-56 shrink-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center gap-2.5 border-b border-slate-200 px-4 py-3.5 dark:border-slate-800">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600 text-white shadow-xs">
            <Database className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
              RolloutDB
            </div>
            <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
              Studio v2.0
            </div>
          </div>
        </div>

        <nav aria-label="Primary navigation" className="flex-1 space-y-1 p-2.5">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = view === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={active ? 'page' : undefined}
                onClick={() => {
                  setView(item.id);
                  setSelectedRunId(null);
                }}
                className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                  active
                    ? 'bg-blue-50 text-blue-700 dark:bg-blue-950/60 dark:text-blue-300'
                    : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100'
                }`}
              >
                <Icon className="h-4 w-4" />
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Bottom Merkle Storage Telemetry & Theme Switch */}
        <div className="space-y-2.5 border-t border-slate-200 p-3 dark:border-slate-800">
          {stats && (
            <div className="rounded-lg bg-slate-50 p-2.5 text-[11px] dark:bg-slate-800/60">
              <div className="flex items-center justify-between font-medium text-slate-600 dark:text-slate-300">
                <span>Merkle Store</span>
                <span className="font-mono-num font-semibold text-blue-600 dark:text-blue-400">
                  {stats.storage.total_compression_ratio.toFixed(1)}×
                </span>
              </div>
              <div className="font-mono-num mt-1 text-[10px] text-slate-500 dark:text-slate-400">
                {formatBytes(stats.storage.raw_message_bytes)} →{' '}
                {formatBytes(stats.storage.compressed_block_bytes)}
              </div>
              <div className="font-mono-num text-[10px] text-slate-500 dark:text-slate-400">
                {stats.storage.unique_prefix_blocks} blocks / {stats.storage.total_block_references}{' '}
                refs
              </div>
            </div>
          )}

          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
              <Radio
                className={`h-3 w-3 ${
                  sseConnected ? 'animate-pulse text-emerald-500' : 'text-slate-400'
                }`}
              />
              {sseConnected ? 'Live SSE' : 'Offline'}
            </span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => void refresh()}
                title="Refresh data"
                aria-label="Refresh data"
                className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              </button>
              <button
                type="button"
                onClick={() => setDark((d) => !d)}
                title="Toggle dark mode"
                aria-label="Toggle dark mode"
                className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800"
              >
                {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              </button>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Workspace */}
      <main className="min-w-0 flex-1 overflow-y-auto p-5 lg:p-6">
        {loadError && (
          <div
            role="alert"
            className="mb-4 flex items-center justify-between rounded-xl border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200"
          >
            <span>Failed to load trajectories: {loadError}</span>
            <button
              type="button"
              onClick={() => setLoadError(null)}
              aria-label="Dismiss error"
              className="rounded p-0.5 hover:bg-red-100 dark:hover:bg-red-900/50"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {selectedRunId ? (
          <TraceDetail
            runId={selectedRunId}
            initialTab={detailTab}
            onBack={() => setSelectedRunId(null)}
            onOpenRun={(id) => openRunDetail(id, 'messages')}
            onCompareRun={openCompareForRun}
          />
        ) : view === 'traces' ? (
          <RunsExplorer
            stats={stats}
            runs={runs}
            knownProjects={knownProjects}
            knownModels={knownModels}
            loading={loading}
            projectFilter={projectFilter}
            statusFilter={statusFilter}
            modelFilter={modelFilter}
            toolFilter={toolFilter}
            searchQuery={searchQuery}
            seqPattern={seqPattern}
            seqMatches={seqMatches}
            seqError={seqError}
            onProjectChange={setProjectFilter}
            onStatusChange={setStatusFilter}
            onModelChange={setModelFilter}
            onToolChange={setToolFilter}
            onSearchChange={setSearchQuery}
            onSeqPatternChange={setSeqPattern}
            onRunSeqMatch={handleSeqMatch}
            onClearSeqMatch={() => {
              setSeqMatches(null);
              setSeqPattern('');
              setSeqError(null);
            }}
            onSelectRun={(id) => openRunDetail(id, 'messages')}
          />
        ) : view === 'diff' ? (
          <DiffLab
            runs={catalogRuns}
            initialPair={comparePair}
            onOpenRun={(id) => openRunDetail(id, 'messages')}
          />
        ) : view === 'analytics' ? (
          <AnalyticsView stats={stats} refreshTick={refreshTick} onOpenRun={openRunDetail} />
        ) : view === 'export' ? (
          <ExportStudio runs={catalogRuns} knownProjects={knownProjects} />
        ) : (
          <AtqlConsole onOpenRun={(id) => openRunDetail(id, 'messages')} />
        )}
      </main>
    </div>
  );
}
