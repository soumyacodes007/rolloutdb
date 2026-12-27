import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Download,
  Flame,
  GitCompare,
  Moon,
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
  const [drawerFullscreen, setDrawerFullscreen] = useState(false);
  const [detailTab, setDetailTab] = useState<'messages' | 'cache'>('messages');
  const [comparePair, setComparePair] = useState<[string, string] | null>(null);

  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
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
      // ignore storage errors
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
    }, 100);
    return () => clearTimeout(timer);
  }, [refresh]);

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

  // Keyboard navigation in LangSmith Trace Drawer: Esc closes, ArrowUp/ArrowDown steps runs
  useEffect(() => {
    if (!selectedRunId) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);
      if (inInput) return;
      // Don't intercept if a modal <dialog> is currently open
      if (document.querySelector('dialog[open]')) return;

      if (e.key === 'Escape') {
        setSelectedRunId(null);
        setDrawerFullscreen(false);
      } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        const pool = view === 'traces' ? runs : catalogRuns;
        const idx = pool.findIndex((r) => r.run_id === selectedRunId);
        if (idx === -1) return;
        const nextIdx = e.key === 'ArrowDown' ? idx + 1 : idx - 1;
        if (nextIdx >= 0 && nextIdx < pool.length) {
          e.preventDefault();
          setSelectedRunId(pool[nextIdx].run_id);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedRunId, runs, catalogRuns, view]);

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
    setDrawerFullscreen(false);
    setView('diff');
  };

  const navItems: Array<{ id: ViewMode; label: string; icon: typeof Activity }> = [
    { id: 'traces', label: 'Tracing Projects', icon: Activity },
    { id: 'diff', label: 'Compare & Errors', icon: GitCompare },
    { id: 'analytics', label: 'Cache & Audit', icon: Flame },
    { id: 'export', label: 'Datasets & RLVR', icon: Download },
    { id: 'atql', label: 'SQL / ATQL', icon: Terminal },
  ];

  const activePool = view === 'traces' ? runs : catalogRuns;
  const activeRunIdx = selectedRunId
    ? activePool.findIndex((r) => r.run_id === selectedRunId)
    : -1;

  const viewTitle: Record<ViewMode, string> = {
    traces: projectFilter === 'ALL' ? 'All Projects' : projectFilter,
    diff: 'Compare & Failure Clusters',
    analytics: 'KV Cache & Redaction Audit',
    export: 'RLVR Datasets & Exports',
    atql: 'ATQL Query Workbench',
  };

  return (
    <div className="flex h-screen overflow-hidden bg-[var(--surface-canvas)] text-[var(--ink-primary)]">
      {/* Slim LangSmith Left Navigation Rail */}
      <aside className="flex h-full w-[212px] shrink-0 flex-col border-r border-zinc-200 bg-[var(--surface-subtle)] dark:border-zinc-800">
        {/* Brand Header */}
        <div className="flex h-12 items-center justify-between border-b border-zinc-200 px-3.5 dark:border-zinc-800">
          <div className="flex items-center gap-2.5">
            <span className="flex h-6 w-6 items-center justify-center rounded-md bg-zinc-900 font-mono text-[11px] font-bold text-white shadow-xs dark:bg-zinc-100 dark:text-zinc-950">
              R
            </span>
            <span className="text-[13.5px] font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              RolloutDB
            </span>
          </div>
          <span className="font-mono-num rounded-full bg-zinc-200/70 px-2 py-0.5 text-[10px] font-medium text-zinc-600 dark:bg-zinc-800 dark:text-zinc-400">
            v2.0
          </span>
        </div>

        {/* Navigation Section */}
        <nav aria-label="Primary navigation" className="flex-1 space-y-0.5 px-2 py-2.5">
          <div className="px-2 pb-1 text-[10px] font-medium tracking-wider text-zinc-500 uppercase dark:text-zinc-500">
            Observability
          </div>
          {navItems.slice(0, 3).map((item) => {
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
                  setDrawerFullscreen(false);
                }}
                className={`flex h-8 w-full items-center gap-2 rounded-md px-2 text-[12.5px] font-medium transition-colors ${
                  active
                    ? 'bg-zinc-200/75 text-zinc-950 dark:bg-zinc-800/90 dark:text-zinc-50'
                    : 'text-zinc-600 hover:bg-zinc-200/40 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800/50 dark:hover:text-zinc-100'
                }`}
              >
                <Icon
                  className={`h-3.5 w-3.5 shrink-0 ${
                    active ? 'text-teal-600 dark:text-teal-400' : 'text-zinc-500 dark:text-zinc-400'
                  }`}
                />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}

          <div className="px-2 pt-3.5 pb-1 text-[10px] font-medium tracking-wider text-zinc-500 uppercase dark:text-zinc-500">
            Post-Training &amp; Query
          </div>
          {navItems.slice(3).map((item) => {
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
                  setDrawerFullscreen(false);
                }}
                className={`flex h-8 w-full items-center gap-2 rounded-md px-2 text-[12.5px] font-medium transition-colors ${
                  active
                    ? 'bg-zinc-200/75 text-zinc-950 dark:bg-zinc-800/90 dark:text-zinc-50'
                    : 'text-zinc-600 hover:bg-zinc-200/40 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800/50 dark:hover:text-zinc-100'
                }`}
              >
                <Icon
                  className={`h-3.5 w-3.5 shrink-0 ${
                    active ? 'text-teal-600 dark:text-teal-400' : 'text-zinc-500 dark:text-zinc-400'
                  }`}
                />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Bottom Storage & Live Connection Footer */}
        <div className="border-t border-zinc-200 px-3 py-2.5 text-[11px] dark:border-zinc-800">
          {stats && (
            <div className="mb-2.5 space-y-1">
              <div className="flex items-center justify-between text-zinc-600 dark:text-zinc-400">
                <span>Merkle Store</span>
                <span className="font-mono-num font-semibold text-zinc-900 dark:text-zinc-100">
                  {stats.storage.total_compression_ratio.toFixed(1)}×
                </span>
              </div>
              <div className="font-mono-num flex items-center justify-between text-[10.5px] text-zinc-500 dark:text-zinc-400">
                <span>
                  {formatBytes(stats.storage.raw_message_bytes)} →{' '}
                  {formatBytes(stats.storage.compressed_block_bytes)}
                </span>
                <span>{stats.storage.unique_prefix_blocks} blk</span>
              </div>
            </div>
          )}

          <div className="flex items-center justify-between border-t border-zinc-200/80 pt-2 dark:border-zinc-800">
            <span className="inline-flex items-center gap-1.5 text-[11px] text-zinc-500 dark:text-zinc-400">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  sseConnected ? 'bg-emerald-500' : 'bg-zinc-400'
                }`}
              />
              {sseConnected ? 'Live' : 'Offline'}
            </span>
            <div className="flex items-center gap-0.5">
              <button
                type="button"
                onClick={() => void refresh()}
                title="Refresh"
                aria-label="Refresh data"
                className="rounded p-1 text-zinc-500 hover:bg-zinc-200/60 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              </button>
              <button
                type="button"
                onClick={() => setDark((d) => !d)}
                title={dark ? 'Switch to light mode' : 'Switch to dark mode'}
                aria-label="Toggle dark mode"
                className="rounded p-1 text-zinc-500 hover:bg-zinc-200/60 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
              >
                {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              </button>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Edge-to-Edge Workbench */}
      <div className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
        {/* Top Breadcrumb Bar */}
        <header className="flex h-12 shrink-0 items-center justify-between border-b border-zinc-200 bg-[var(--surface-canvas)] px-5 dark:border-zinc-800">
          <div className="flex items-center gap-2 text-[12.5px]">
            <span className="text-zinc-500 dark:text-zinc-400">Workspace</span>
            <span className="text-zinc-300 dark:text-zinc-700">/</span>
            <span className="font-medium text-zinc-900 dark:text-zinc-100">{viewTitle[view]}</span>
            {selectedRunId && (
              <>
                <span className="text-zinc-300 dark:text-zinc-700">/</span>
                <span className="font-mono-num text-[11.5px] text-zinc-500 dark:text-zinc-400">
                  {selectedRunId}
                </span>
              </>
            )}
          </div>
          {stats && (
            <div className="font-mono-num hidden items-center gap-4 text-[11px] text-zinc-500 md:flex dark:text-zinc-400">
              <span>
                <strong className="font-medium text-zinc-900 dark:text-zinc-100">
                  {stats.storage.total_runs}
                </strong>{' '}
                runs
              </span>
              <span>
                <strong className="font-medium text-zinc-900 dark:text-zinc-100">
                  {stats.storage.total_steps}
                </strong>{' '}
                spans
              </span>
              <span>
                <strong className="font-medium text-teal-600 dark:text-teal-400">
                  {stats.storage.dedup_ratio.toFixed(1)}×
                </strong>{' '}
                dedup
              </span>
            </div>
          )}
        </header>

        {loadError && (
          <div
            role="alert"
            className="flex shrink-0 items-center justify-between border-b border-red-200 bg-red-50 px-4 py-2 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/30 dark:text-red-300"
          >
            <span>Failed to load trajectories: {loadError}</span>
            <button
              type="button"
              onClick={() => setLoadError(null)}
              aria-label="Dismiss error"
              className="rounded p-0.5 hover:bg-red-100 dark:hover:bg-red-900/40"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Active View Surface */}
        <main className="relative flex min-h-0 flex-1 flex-col overflow-hidden">
          {view === 'traces' ? (
            <RunsExplorer
              stats={stats}
              runs={runs}
              selectedRunId={selectedRunId}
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

          {/* LangSmith Slide-Over Trace Drawer with Dimmed Scrim (No Visual Word Clipping) */}
          {selectedRunId && (
            <div
              className="absolute inset-0 z-30 flex justify-end bg-zinc-950/20 backdrop-blur-[1.5px] transition-opacity dark:bg-black/55"
              onClick={() => {
                setSelectedRunId(null);
                setDrawerFullscreen(false);
              }}
            >
              <div
                onClick={(e) => e.stopPropagation()}
                className={`flex h-full flex-col bg-[var(--surface-canvas)] shadow-[-16px_0_48px_rgba(0,0,0,0.14)] dark:shadow-[-16px_0_48px_rgba(0,0,0,0.65)] ${
                  drawerFullscreen
                    ? 'w-full'
                    : 'w-full border-l border-zinc-200/90 lg:w-[88%] xl:w-[84%] lg:rounded-l-xl dark:border-zinc-800'
                }`}
              >
                <TraceDetail
                  runId={selectedRunId}
                  initialTab={detailTab}
                  fullscreen={drawerFullscreen}
                  onToggleFullscreen={() => setDrawerFullscreen((f) => !f)}
                  hasPrev={activeRunIdx > 0}
                  hasNext={activeRunIdx >= 0 && activeRunIdx < activePool.length - 1}
                  onPrevRun={() => {
                    if (activeRunIdx > 0) setSelectedRunId(activePool[activeRunIdx - 1].run_id);
                  }}
                  onNextRun={() => {
                    if (activeRunIdx >= 0 && activeRunIdx < activePool.length - 1) {
                      setSelectedRunId(activePool[activeRunIdx + 1].run_id);
                    }
                  }}
                  onBack={() => {
                    setSelectedRunId(null);
                    setDrawerFullscreen(false);
                  }}
                  onOpenRun={(id) => openRunDetail(id, 'messages')}
                  onCompareRun={openCompareForRun}
                />
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
