import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  Code2,
  Copy,
  Flame,
  GitBranch,
  GitCompare,
  Layers,
  MessageSquare,
  Sparkles,
  Wrench,
  X,
} from 'lucide-react';
import {
  fetchRunCache,
  fetchRunDetail,
  forkRunAtStep,
  formatCost,
  formatDuration,
  formatTokens,
} from '../api';
import type {
  CacheAnalysisReport,
  ForkResult,
  RunDetail,
  StepRecord,
  TurnCacheEvent,
} from '../types';
import { StatusPill } from './RunsExplorer';

interface TraceDetailProps {
  runId: string;
  initialTab?: InspectorTab;
  onBack: () => void;
  onOpenRun: (runId: string) => void;
  onCompareRun?: (runId: string) => void;
}

type InspectorTab = 'messages' | 'tools' | 'tokens' | 'cache' | 'raw';

export function TraceDetail({
  runId,
  initialTab = 'messages',
  onBack,
  onOpenRun,
  onCompareRun,
}: TraceDetailProps) {
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [cacheReport, setCacheReport] = useState<CacheAnalysisReport | null>(null);
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [tab, setTab] = useState<InspectorTab>(initialTab);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Fork modal state (native <dialog> via ref)
  const forkDialogRef = useRef<HTMLDialogElement | null>(null);
  const [forkStep, setForkStep] = useState<number>(0);
  const [forkChildId, setForkChildId] = useState('');
  const [forking, setForking] = useState(false);
  const [forkResult, setForkResult] = useState<ForkResult | null>(null);
  const [forkError, setForkError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    };
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    setDetail(null);
    setTab(initialTab);
    setForkChildId('');
    setForkResult(null);
    Promise.all([fetchRunDetail(runId), fetchRunCache(runId)])
      .then(([d, c]) => {
        if (!active) return;
        setDetail(d);
        setCacheReport(c);
        setSelectedIdx(0);
        setForkStep(d.steps.length > 1 ? d.steps[Math.min(2, d.steps.length - 1)].step_index : 0);
      })
      .catch((e) => {
        if (active) setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [runId, initialTab]);

  const bustBySpan = useMemo(() => {
    const map = new Map<string, TurnCacheEvent>();
    if (cacheReport) {
      for (const t of cacheReport.turns) {
        if (t.busted) map.set(t.span_id, t);
      }
    }
    return map;
  }, [cacheReport]);

  const stepDepths = useMemo(() => {
    const map = new Map<string, number>();
    if (!detail) return map;
    const byId = new Map<string, StepRecord>();
    for (const s of detail.steps) byId.set(s.span_id, s);
    for (const s of detail.steps) {
      let depth = 0;
      let cur = s.parent_span_id;
      const seen = new Set<string>([s.span_id]);
      while (cur && byId.has(cur) && !seen.has(cur) && depth < 6) {
        seen.add(cur);
        depth += 1;
        cur = byId.get(cur)!.parent_span_id;
      }
      map.set(s.span_id, depth);
    }
    return map;
  }, [detail]);

  // True timestamp-based Gantt timeline bars (parent spans enclose child spans properly)
  const ganttBars = useMemo(() => {
    const bars = new Map<string, { leftPct: number; widthPct: number }>();
    if (!detail || detail.steps.length === 0) return bars;

    const childParentIds = new Set<string>();
    for (const s of detail.steps) {
      if (s.parent_span_id) childParentIds.add(s.parent_span_id);
    }

    const parsed = detail.steps.map((s) => {
      const start = Date.parse(s.started_at);
      const dur = Math.max(0, s.duration_ms);
      return { span_id: s.span_id, start, end: start + dur, dur };
    });

    const allValid = parsed.every((p) => Number.isFinite(p.start));
    const minStart = allValid ? Math.min(...parsed.map((p) => p.start)) : NaN;
    const maxEnd = allValid ? Math.max(...parsed.map((p) => p.end)) : NaN;

    if (allValid && maxEnd > minStart) {
      const totalSpan = maxEnd - minStart;
      // Compute true recursive subtree end per parent span (never stretching unrelated containers to global maxEnd)
      const childrenByParent = new Map<string, string[]>();
      const endById = new Map<string, number>();
      for (const s of detail.steps) {
        if (s.parent_span_id) {
          const list = childrenByParent.get(s.parent_span_id) ?? [];
          list.push(s.span_id);
          childrenByParent.set(s.parent_span_id, list);
        }
      }
      for (const p of parsed) {
        endById.set(p.span_id, p.end);
      }
      const subtreeEndMemo = new Map<string, number>();
      const getSubtreeEnd = (id: string, visiting: Set<string>): number => {
        const cached = subtreeEndMemo.get(id);
        if (cached !== undefined) return cached;
        let best = endById.get(id) ?? minStart;
        if (visiting.has(id)) return best;
        visiting.add(id);
        for (const cid of childrenByParent.get(id) ?? []) {
          best = Math.max(best, getSubtreeEnd(cid, visiting));
        }
        visiting.delete(id);
        subtreeEndMemo.set(id, best);
        return best;
      };

      for (const p of parsed) {
        const effectiveEnd = getSubtreeEnd(p.span_id, new Set());
        const leftPct = Math.max(0, Math.min(98, ((p.start - minStart) / totalSpan) * 100));
        const rawWidth = ((effectiveEnd - p.start) / totalSpan) * 100;
        const widthPct = Math.max(2, Math.min(100 - leftPct, rawWidth));
        bars.set(p.span_id, { leftPct, widthPct });
      }
      return bars;
    }

    // Sequential fallback excluding container spans from cursor advance
    const leafTotal = Math.max(
      1,
      detail.steps
        .filter((s) => !childParentIds.has(s.span_id))
        .reduce((acc, s) => acc + Math.max(s.duration_ms, 1), 0)
    );
    let cursor = 0;
    for (const s of detail.steps) {
      if (childParentIds.has(s.span_id)) {
        bars.set(s.span_id, { leftPct: 0, widthPct: 100 });
      } else {
        const d = Math.max(s.duration_ms, 1);
        const leftPct = Math.min(97, (cursor / leafTotal) * 100);
        const widthPct = Math.max(2, Math.min(100 - leftPct, (d / leafTotal) * 100));
        bars.set(s.span_id, { leftPct, widthPct });
        cursor += d;
      }
    }
    return bars;
  }, [detail]);

  const selectedStep = detail?.steps[selectedIdx] ?? null;

  const openForkModal = () => {
    setForkResult(null);
    setForkError(null);
    setForkChildId('');
    setForkStep(selectedStep?.step_index ?? 0);
    forkDialogRef.current?.showModal();
  };

  const closeForkModal = () => {
    forkDialogRef.current?.close();
  };

  const handleConfirmFork = async (e: React.FormEvent) => {
    e.preventDefault();
    setForking(true);
    setForkError(null);
    try {
      const res = await forkRunAtStep(runId, forkStep, forkChildId);
      setForkResult(res);
    } catch (err) {
      setForkError(err instanceof Error ? err.message : String(err));
    } finally {
      setForking(false);
    }
  };

  const handleCopyJson = async () => {
    if (!selectedStep || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(selectedStep, null, 2));
      setCopied(true);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  if (loading) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        Loading trace waterfall...
      </div>
    );
  }

  if (error || !detail) {
    return (
      <div className="space-y-3 rounded-xl border border-red-200 bg-red-50 p-6 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/30 dark:text-red-300">
        <div>Failed to load trace: {error}</div>
        <button
          type="button"
          onClick={onBack}
          className="inline-flex items-center gap-1.5 rounded-lg bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-xs"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Traces
        </button>
      </div>
    );
  }

  const { run, steps, evals } = detail;

  return (
    <div className="flex h-full flex-col gap-4">
      {/* Top Breadcrumb & Summary Header */}
      <header className="rounded-xl border border-slate-200 bg-white px-4 py-3.5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={onBack}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              <ArrowLeft className="h-3.5 w-3.5" /> Traces
            </button>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-base font-semibold text-slate-900 dark:text-white">
                  {run.name}
                </h1>
                <StatusPill status={run.status} />
                {run.reward !== null && (
                  <span className="font-mono-num rounded-full bg-slate-100 px-2 py-0.5 text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                    reward {run.reward.toFixed(2)}
                  </span>
                )}
                {run.parent_run_id && (
                  <button
                    type="button"
                    onClick={() => onOpenRun(run.parent_run_id!)}
                    className="inline-flex items-center gap-1 rounded-full bg-violet-50 px-2 py-0.5 font-mono text-[11px] font-medium text-violet-700 hover:bg-violet-100 dark:bg-violet-950/60 dark:text-violet-300"
                  >
                    <GitBranch className="h-3 w-3" /> forked from {run.parent_run_id} @ step{' '}
                    {run.fork_step}
                  </button>
                )}
              </div>
              <div className="font-mono-num mt-0.5 flex flex-wrap items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
                <span>{run.run_id}</span>
                <span>• {run.model ?? 'multi-model'}</span>
                <span>
                  • {formatTokens(run.total_input_tokens)} in /{' '}
                  {formatTokens(run.total_output_tokens)} out
                </span>
                <span>• {formatCost(run.total_cost_usd)}</span>
                <span>• {formatDuration(run.total_duration_ms)}</span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {onCompareRun && (
              <button
                type="button"
                onClick={() => onCompareRun(runId)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
              >
                <GitCompare className="h-3.5 w-3.5" /> Compare Run
              </button>
            )}
            <button
              type="button"
              disabled={steps.length === 0}
              onClick={openForkModal}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white shadow-xs hover:bg-blue-700 disabled:opacity-40"
            >
              <GitBranch className="h-3.5 w-3.5" /> Fork at Step {selectedStep?.step_index ?? 0}
            </button>
          </div>
        </div>

        {/* Inline Prompt Cache Bust Alert Banner */}
        {cacheReport && cacheReport.bust_count > 0 && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50/80 px-3 py-2 text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
            <div className="flex items-center gap-2">
              <Flame className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
              <span>
                <strong>{cacheReport.bust_count} Prompt Cache Busts</strong> detected (primary
                cause:{' '}
                <code className="rounded bg-amber-100 px-1 py-0.5 font-mono dark:bg-amber-900/70">
                  {cacheReport.primary_cause}
                </code>
                ) — wasted{' '}
                <strong className="font-mono-num">
                  {formatTokens(cacheReport.total_wasted_tokens)} tokens (
                  {formatCost(cacheReport.total_wasted_cost_usd)})
                </strong>
                .
              </span>
            </div>
            <button
              type="button"
              onClick={() => setTab('cache')}
              className="rounded-md bg-amber-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-amber-700"
            >
              Inspect Cache Forensics
            </button>
          </div>
        )}
      </header>

      {/* Split-Pane Waterfall (Left) + Tabbed Inspector (Right) */}
      <div className="grid min-h-[540px] flex-1 grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: Call Tree & Gantt Waterfall */}
        <section className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs lg:col-span-5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50/70 px-3.5 py-2.5 dark:border-slate-800 dark:bg-slate-800/40">
            <span className="text-xs font-semibold tracking-wide text-slate-600 uppercase dark:text-slate-300">
              Execution Waterfall ({steps.length} spans)
            </span>
            <span className="font-mono-num text-[11px] text-slate-400">
              Total {formatDuration(run.total_duration_ms)}
            </span>
          </div>

          <div className="divide-y divide-slate-100 overflow-y-auto dark:divide-slate-800/70">
            {steps.map((step, idx) => {
              const depth = stepDepths.get(step.span_id) ?? 0;
              const bust = bustBySpan.get(step.span_id);
              const bar = ganttBars.get(step.span_id) ?? { leftPct: 0, widthPct: 100 };
              const isSelected = idx === selectedIdx;

              return (
                <button
                  key={step.span_id}
                  type="button"
                  aria-current={isSelected ? 'step' : undefined}
                  onClick={() => setSelectedIdx(idx)}
                  className={`block w-full px-3 py-2.5 text-left transition ${
                    isSelected
                      ? 'bg-blue-50/90 ring-1 ring-inset ring-blue-200 dark:bg-blue-950/40 dark:ring-blue-800'
                      : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                  }`}
                >
                  <div
                    className="flex items-center justify-between gap-2"
                    style={{ paddingLeft: `${depth * 14}px` }}
                  >
                    <div className="flex min-w-0 items-center gap-1.5">
                      <span className="font-mono-num text-[10px] text-slate-400">
                        #{step.step_index}
                      </span>
                      <KindBadge kind={step.kind} />
                      <span className="truncate text-xs font-medium text-slate-900 dark:text-slate-100">
                        {step.tool_name ?? step.name}
                      </span>
                      {step.status === 'ERROR' && (
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-red-500" />
                      )}
                      {bust && (
                        <span className="inline-flex shrink-0 items-center gap-0.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800 dark:bg-amber-900/70 dark:text-amber-200">
                          <Flame className="h-2.5 w-2.5" /> BUST
                        </span>
                      )}
                    </div>
                    <span className="font-mono-num shrink-0 text-[11px] text-slate-500 dark:text-slate-400">
                      {formatDuration(step.duration_ms)}
                    </span>
                  </div>

                  {/* Proportional Gantt Bar + Token pill */}
                  <div
                    className="mt-1.5 flex items-center gap-2"
                    style={{ paddingLeft: `${depth * 14}px` }}
                  >
                    <div className="relative h-1.5 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                      <div
                        className={`absolute top-0 h-full rounded-full ${
                          step.status === 'ERROR'
                            ? 'bg-red-500'
                            : bust
                              ? 'bg-amber-500'
                              : step.kind === 'LLM'
                                ? 'bg-blue-500'
                                : step.kind === 'AGENT'
                                  ? 'bg-violet-500'
                                  : 'bg-emerald-500'
                        }`}
                        style={{ left: `${bar.leftPct}%`, width: `${bar.widthPct}%` }}
                      />
                    </div>
                    {(step.input_tokens > 0 || step.output_tokens > 0) && (
                      <span className="font-mono-num text-[10px] text-slate-400">
                        {formatTokens(step.input_tokens)}→{formatTokens(step.output_tokens)}
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>

          {evals.length > 0 && (
            <div className="border-t border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/40">
              <div className="mb-1.5 text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
                Evaluations ({evals.length})
              </div>
              <div className="space-y-1">
                {evals.map((ev) => (
                  <div
                    key={ev.eval_id}
                    className="flex items-center justify-between rounded-md bg-white px-2.5 py-1.5 text-xs ring-1 ring-slate-200 dark:bg-slate-900 dark:ring-slate-700"
                  >
                    <span className="font-medium text-slate-800 dark:text-slate-200">
                      {ev.name}
                    </span>
                    <span
                      className={`font-mono-num font-semibold ${
                        ev.passed ? 'text-emerald-600' : 'text-red-600'
                      }`}
                    >
                      {ev.score.toFixed(2)} ({ev.passed ? 'PASS' : 'FAIL'})
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        {/* Right: Tabbed Step Inspector */}
        <section className="flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs lg:col-span-7 dark:border-slate-800 dark:bg-slate-900">
          <div
            role="tablist"
            aria-label="Step inspector tabs"
            onKeyDown={(e) => {
              const order: InspectorTab[] = ['messages', 'tools', 'tokens', 'cache', 'raw'];
              const cur = order.indexOf(tab);
              let nextIdx = -1;
              if (e.key === 'ArrowRight') nextIdx = (cur + 1) % order.length;
              else if (e.key === 'ArrowLeft') nextIdx = (cur - 1 + order.length) % order.length;
              else if (e.key === 'Home') nextIdx = 0;
              else if (e.key === 'End') nextIdx = order.length - 1;
              if (nextIdx >= 0) {
                e.preventDefault();
                const nextTab = order[nextIdx];
                setTab(nextTab);
                document.getElementById(`tab-${nextTab}`)?.focus();
              }
            }}
            className="flex items-center gap-1 overflow-x-auto border-b border-slate-200 bg-slate-50/70 px-3 pt-2 dark:border-slate-800 dark:bg-slate-800/40"
          >
            {(
              [
                { id: 'messages', label: 'Messages', icon: MessageSquare },
                {
                  id: 'tools',
                  label: `Tools (${selectedStep?.tool_calls.length ?? 0})`,
                  icon: Wrench,
                },
                {
                  id: 'tokens',
                  label: `Tokens (${selectedStep?.token_ids?.length ?? 0})`,
                  icon: Sparkles,
                },
                {
                  id: 'cache',
                  label: `Cache (${cacheReport?.bust_count ?? 0})`,
                  icon: Flame,
                },
                { id: 'raw', label: 'JSON', icon: Code2 },
              ] as const
            ).map((t) => {
              const Icon = t.icon;
              const active = tab === t.id;
              return (
                <button
                  key={t.id}
                  id={`tab-${t.id}`}
                  role="tab"
                  tabIndex={active ? 0 : -1}
                  aria-selected={active}
                  aria-controls={`panel-${t.id}`}
                  type="button"
                  onClick={() => setTab(t.id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-2.5 py-2 text-xs font-medium transition ${
                    active
                      ? 'border-blue-600 text-blue-600 dark:border-blue-400 dark:text-blue-400'
                      : 'border-transparent text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {t.label}
                </button>
              );
            })}
          </div>

          <div
            id={`panel-${tab}`}
            role="tabpanel"
            aria-labelledby={`tab-${tab}`}
            className="flex-1 overflow-y-auto p-4"
          >
            {tab === 'cache' ? (
              <CacheTab report={cacheReport} />
            ) : !selectedStep ? (
              <div className="py-10 text-center text-xs text-slate-500 dark:text-slate-400">
                No steps recorded for this run.
              </div>
            ) : (
              <>
                {tab === 'messages' && <MessagesTab step={selectedStep} />}
                {tab === 'tools' && <ToolCallsTab step={selectedStep} />}
                {tab === 'tokens' && <TokensTab step={selectedStep} />}
                {tab === 'raw' && (
                  <div>
                    <div className="mb-2 flex justify-end">
                      <button
                        type="button"
                        onClick={() => void handleCopyJson()}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2.5 py-1 text-xs text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300"
                      >
                        {copied ? (
                          <Check className="h-3.5 w-3.5 text-emerald-600" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                        {copied ? 'Copied' : 'Copy JSON'}
                      </button>
                    </div>
                    <pre className="overflow-x-auto rounded-lg bg-slate-950 p-3.5 font-mono text-xs text-slate-100">
                      {JSON.stringify(selectedStep, null, 2)}
                    </pre>
                  </div>
                )}
              </>
            )}
          </div>
        </section>
      </div>

      {/* Native <dialog> Modal for 1-Click CoW Fork */}
      <dialog
        ref={forkDialogRef}
        aria-labelledby="fork-dialog-title"
        {...({ closedby: 'any' } as Record<string, string>)}
        onClick={(e) => {
          if (e.target === forkDialogRef.current) {
            closeForkModal();
          }
        }}
        className="m-auto w-full max-w-lg rounded-2xl border border-slate-200 bg-white p-0 text-slate-900 shadow-xl dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
      >
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
          <h2 id="fork-dialog-title" className="flex items-center gap-2 text-sm font-semibold">
            <GitBranch className="h-4 w-4 text-blue-600" />
            Zero-Copy CoW Fork
          </h2>
          <button
            type="button"
            onClick={closeForkModal}
            aria-label="Close dialog"
            className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600 dark:hover:bg-slate-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="p-5">
          {!forkResult ? (
            <form onSubmit={handleConfirmFork} className="space-y-4">
              <p className="text-xs text-slate-600 dark:text-slate-300">
                Branches <code className="font-mono font-semibold">{runId}</code> with{' '}
                <strong>0 extra prefix bytes</strong> by referencing the parent&apos;s BLAKE3 Merkle
                prefix blocks and generating tool playback cassettes for remaining steps.
              </p>
              <div>
                <label
                  htmlFor="fork-step-select"
                  className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Fork at Step Index
                </label>
                <select
                  id="fork-step-select"
                  value={forkStep}
                  onChange={(e) => setForkStep(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                >
                  {steps.map((s) => (
                    <option key={s.span_id} value={s.step_index}>
                      Step #{s.step_index} — {s.kind}: {s.tool_name ?? s.name} ({s.status})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label
                  htmlFor="fork-child-id"
                  className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
                >
                  Optional Child Run ID
                </label>
                <input
                  id="fork-child-id"
                  type="text"
                  value={forkChildId}
                  onChange={(e) => setForkChildId(e.target.value)}
                  placeholder="auto-generated if blank"
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                />
              </div>
              {forkError && (
                <p role="alert" className="text-xs text-red-600 dark:text-red-400">
                  {forkError}
                </p>
              )}
              <div className="flex justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={closeForkModal}
                  className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={forking}
                  className="rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
                >
                  {forking ? 'Forking...' : 'Create Zero-Copy Fork'}
                </button>
              </div>
            </form>
          ) : (
            <div className="space-y-3 text-xs">
              <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-emerald-900 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200">
                Created CoW fork{' '}
                <code className="font-mono font-semibold">{forkResult.fork.child_run_id}</code> at
                step #{forkResult.fork.fork_step}.
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800">
                  <div className="text-[11px] text-slate-500">Reconstructed Messages</div>
                  <div className="font-mono-num text-base font-semibold">
                    {forkResult.reconstructed_messages.length}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800">
                  <div className="text-[11px] text-slate-500">Tool Playback Cassettes</div>
                  <div className="font-mono-num text-base font-semibold">
                    {forkResult.tool_cassettes.length}
                  </div>
                </div>
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={closeForkModal}
                  className="rounded-lg border border-slate-200 px-3 py-1.5 font-medium text-slate-600 dark:border-slate-700 dark:text-slate-300"
                >
                  Close
                </button>
                <button
                  type="button"
                  onClick={() => {
                    closeForkModal();
                    onOpenRun(forkResult.fork.child_run_id);
                  }}
                  className="rounded-lg bg-blue-600 px-3.5 py-1.5 font-medium text-white hover:bg-blue-700"
                >
                  Open Forked Run
                </button>
              </div>
            </div>
          )}
        </div>
      </dialog>
    </div>
  );
}

function MessagesTab({ step }: { step: StepRecord }) {
  return (
    <div className="space-y-3">
      {step.error_message && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200">
          <div className="mb-1 font-semibold">Error</div>
          <pre className="whitespace-pre-wrap font-mono">{step.error_message}</pre>
        </div>
      )}

      {step.input_messages.length > 0 ? (
        <div className="space-y-2.5">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span className="font-semibold tracking-wide uppercase">
              Reconstructed Merkle Prompt ({step.input_messages.length} messages)
            </span>
            {step.prefix_hash && (
              <span className="font-mono text-[11px] text-slate-400">
                prefix: {step.prefix_hash.slice(0, 12)}…
              </span>
            )}
          </div>
          {step.input_messages.map((m, i) => (
            <div
              key={i}
              className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/40"
            >
              <div className="mb-1 flex items-center justify-between">
                <span className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-700 uppercase dark:bg-slate-700 dark:text-slate-200">
                  [{i}] {m.role}
                </span>
                {step.block_hashes[i] && (
                  <span className="font-mono text-[10px] text-slate-400">
                    blake3:{step.block_hashes[i].slice(0, 10)}
                  </span>
                )}
              </div>
              {m.content && (
                <pre className="max-h-48 overflow-y-auto whitespace-pre-wrap font-mono text-xs text-slate-800 dark:text-slate-200">
                  {m.content}
                </pre>
              )}
              {m.tool_calls && m.tool_calls.length > 0 && (
                <div className="mt-2 space-y-1">
                  {m.tool_calls.map((tc, j) => (
                    <div
                      key={`${tc.id}-${j}`}
                      className="rounded bg-slate-100 px-2 py-1 font-mono text-[11px] text-blue-700 dark:bg-slate-900 dark:text-blue-300"
                    >
                      call {tc.name}({JSON.stringify(tc.arguments)})
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      ) : (
        step.input_text && (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-800/40">
            <div className="mb-1 text-[11px] font-semibold text-slate-500 uppercase">Input</div>
            <pre className="whitespace-pre-wrap font-mono text-xs text-slate-800 dark:text-slate-200">
              {step.input_text}
            </pre>
          </div>
        )
      )}

      {step.output_text && (
        <div className="rounded-lg border border-blue-200 bg-blue-50/50 p-3 dark:border-blue-900/60 dark:bg-blue-950/30">
          <div className="mb-1 text-[11px] font-semibold text-blue-700 uppercase dark:text-blue-300">
            Output
          </div>
          <pre className="whitespace-pre-wrap font-mono text-xs text-slate-900 dark:text-slate-100">
            {step.output_text}
          </pre>
        </div>
      )}

      {!step.error_message &&
        step.input_messages.length === 0 &&
        !step.input_text &&
        !step.output_text && (
          <div className="py-10 text-center text-xs text-slate-500 dark:text-slate-400">
            No input messages or text payload recorded for step #{step.step_index}.
          </div>
        )}
    </div>
  );
}

function ToolCallsTab({ step }: { step: StepRecord }) {
  if (step.tool_calls.length === 0) {
    return (
      <div className="py-10 text-center text-xs text-slate-500">
        No tool calls emitted on step #{step.step_index}.
      </div>
    );
  }
  return (
    <div className="space-y-3">
      {step.tool_calls.map((tc, idx) => (
        <div
          key={`${tc.id}-${idx}`}
          className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5 dark:border-slate-800 dark:bg-slate-800/40"
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-blue-700 dark:text-blue-400">
              <Wrench className="h-3.5 w-3.5" /> {tc.name}
            </span>
            <span className="font-mono text-[11px] text-slate-400">{tc.id}</span>
          </div>
          <pre className="overflow-x-auto rounded-md bg-slate-950 p-3 font-mono text-xs text-slate-100">
            {JSON.stringify(tc.arguments, null, 2)}
          </pre>
        </div>
      ))}
    </div>
  );
}

const TOKENS_PAGE_SIZE = 256;

function TokensTab({ step }: { step: StepRecord }) {
  const [visibleCount, setVisibleCount] = useState(TOKENS_PAGE_SIZE);

  useEffect(() => {
    setVisibleCount(TOKENS_PAGE_SIZE);
  }, [step.span_id]);

  if (!step.token_ids || step.token_ids.length === 0) {
    return (
      <div className="py-10 text-center text-xs text-slate-500">
        No exact RL <code>token_ids</code> captured for this step. Enable logprobs/token_ids on your
        vLLM/OpenAI proxy or SDK ingest.
      </div>
    );
  }
  const hasMask = Array.isArray(step.loss_mask) && step.loss_mask.length > 0;
  const mask = step.loss_mask ?? [];
  const lps = step.logprobs ?? [];
  const isTrained = (i: number) => (hasMask ? Boolean(mask[i]) : true);
  const trainedCount = step.token_ids.reduce((acc, _, i) => acc + (isTrained(i) ? 1 : 0), 0);
  const slice = step.token_ids.slice(0, visibleCount);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3 rounded-lg bg-slate-50 px-3 py-2 text-xs dark:bg-slate-800/60">
        <span className="font-mono-num">
          <strong>{step.token_ids.length}</strong> exact token IDs (0% retokenization drift)
        </span>
        {hasMask ? (
          <>
            <span className="text-blue-700 dark:text-blue-400">
              ■ Assistant trained (loss_mask=1): {trainedCount}
            </span>
            <span className="text-slate-500">
              ■ Prompt/Tool masked (loss_mask=0): {step.token_ids.length - trainedCount}
            </span>
          </>
        ) : (
          <span className="text-slate-500">loss_mask not recorded (all tokens highlighted)</span>
        )}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {slice.map((tid, i) => {
          const active = isTrained(i);
          const lp = lps[i];
          const hasLp = typeof lp === 'number' && Number.isFinite(lp);
          return (
            <div
              key={i}
              title={`pos=${i} token_id=${tid} logprob=${hasLp ? lp.toFixed(4) : 'n/a'} loss_mask=${active ? 1 : 0}`}
              className={`font-mono-num rounded-md border px-2 py-1 text-[11px] ${
                active
                  ? 'border-blue-200 bg-blue-50 text-blue-900 dark:border-blue-800 dark:bg-blue-950/60 dark:text-blue-200'
                  : 'border-slate-200 bg-slate-100 text-slate-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-400'
              }`}
            >
              <div className="font-semibold">{tid}</div>
              {hasLp && <div className="text-[10px] opacity-75">{lp.toFixed(2)}</div>}
            </div>
          );
        })}
      </div>
      {step.token_ids.length > visibleCount && (
        <div className="flex items-center justify-between pt-2 text-xs text-slate-500">
          <span>
            Showing {visibleCount} of {step.token_ids.length} tokens
          </span>
          <button
            type="button"
            onClick={() => setVisibleCount((n) => n + TOKENS_PAGE_SIZE)}
            className="rounded-lg border border-slate-200 px-3 py-1 font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            Load next {TOKENS_PAGE_SIZE}
          </button>
        </div>
      )}
    </div>
  );
}

function CacheTab({ report }: { report: CacheAnalysisReport | null }) {
  if (!report || report.turns.length === 0) {
    return (
      <div className="py-10 text-center text-xs text-slate-500">
        No multi-turn LLM prompt history available for cache analysis.
      </div>
    );
  }
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <MiniStat label="LLM Turns" value={String(report.total_llm_turns)} />
        <MiniStat label="Cache Hit Rate" value={`${(report.cache_hit_rate * 100).toFixed(1)}%`} />
        <MiniStat label="Busts Detected" value={String(report.bust_count)} />
        <MiniStat label="Wasted Cost" value={formatCost(report.total_wasted_cost_usd)} />
      </div>

      <div className="space-y-2">
        {report.turns.map((t) => (
          <div
            key={t.span_id}
            className={`rounded-lg border p-3 text-xs ${
              t.busted
                ? 'border-amber-200 bg-amber-50/70 dark:border-amber-900/60 dark:bg-amber-950/30'
                : 'border-slate-200 bg-slate-50/60 dark:border-slate-800 dark:bg-slate-800/40'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="font-mono-num font-semibold">Step #{t.step_index}</span>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                    t.busted
                      ? 'bg-amber-200/80 text-amber-900 dark:bg-amber-900 dark:text-amber-100'
                      : 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300'
                  }`}
                >
                  {t.cause}
                </span>
                {t.divergence_message_index !== null && (
                  <span className="font-mono text-[11px] text-amber-800 dark:text-amber-300">
                    diverged @ msg[{t.divergence_message_index}]
                  </span>
                )}
              </div>
              <div className="font-mono-num text-[11px] text-slate-600 dark:text-slate-300">
                {formatTokens(t.cached_tokens)}/{formatTokens(t.input_tokens)} cached
                {t.wasted_tokens > 0 && (
                  <span className="ml-2 font-semibold text-amber-700 dark:text-amber-300">
                    -{formatTokens(t.wasted_tokens)} tok ({formatCost(t.wasted_cost_usd)})
                  </span>
                )}
              </div>
            </div>
            <p className="mt-1.5 text-slate-600 dark:text-slate-300">{t.explanation}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

function MiniStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 dark:border-slate-800 dark:bg-slate-800/50">
      <div className="text-[11px] text-slate-500">{label}</div>
      <div className="font-mono-num text-base font-semibold text-slate-900 dark:text-white">
        {value}
      </div>
    </div>
  );
}

function KindBadge({ kind }: { kind: string }) {
  const styles: Record<string, string> = {
    AGENT: 'bg-violet-100 text-violet-800 dark:bg-violet-950 dark:text-violet-300',
    LLM: 'bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300',
    TOOL: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300',
    MCP: 'bg-cyan-100 text-cyan-800 dark:bg-cyan-950 dark:text-cyan-300',
    RETRIEVER: 'bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300',
  };
  return (
    <span
      className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
        styles[kind] ?? 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
      }`}
    >
      {kind === 'AGENT' && <Layers className="h-2.5 w-2.5" />}
      {kind}
    </span>
  );
}
