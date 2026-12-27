import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Code2,
  Copy,
  Cpu,
  Flame,
  GitBranch,
  GitCompare,
  Maximize2,
  Minimize2,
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
import { JsonHighlight } from './JsonHighlight';
import { StatusDot } from './RunsExplorer';

type InspectorTab = 'messages' | 'tools' | 'tokens' | 'cache' | 'raw';

interface TraceDetailProps {
  runId: string;
  initialTab?: InspectorTab;
  fullscreen?: boolean;
  onToggleFullscreen?: () => void;
  hasPrev?: boolean;
  hasNext?: boolean;
  onPrevRun?: () => void;
  onNextRun?: () => void;
  onBack: () => void;
  onOpenRun: (runId: string) => void;
  onCompareRun?: (runId: string) => void;
}

export function TraceDetail({
  runId,
  initialTab = 'messages',
  fullscreen = false,
  onToggleFullscreen,
  hasPrev = false,
  hasNext = false,
  onPrevRun,
  onNextRun,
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

  const ganttBars = useMemo(() => {
    const bars = new Map<string, { leftPct: number; widthPct: number }>();
    if (!detail || detail.steps.length === 0) return bars;

    const childParentIds = new Set<string>();
    const childrenByParent = new Map<string, string[]>();
    for (const s of detail.steps) {
      if (s.parent_span_id) {
        childParentIds.add(s.parent_span_id);
        const list = childrenByParent.get(s.parent_span_id) ?? [];
        list.push(s.span_id);
        childrenByParent.set(s.parent_span_id, list);
      }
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
      const endById = new Map<string, number>();
      for (const p of parsed) endById.set(p.span_id, p.end);

      const memo = new Map<string, number>();
      const getSubtreeEnd = (id: string, visiting: Set<string>): number => {
        const cached = memo.get(id);
        if (cached !== undefined) return cached;
        let best = endById.get(id) ?? minStart;
        if (visiting.has(id)) return best;
        visiting.add(id);
        for (const cid of childrenByParent.get(id) ?? []) {
          best = Math.max(best, getSubtreeEnd(cid, visiting));
        }
        visiting.delete(id);
        memo.set(id, best);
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
      <div className="flex flex-1 flex-col">
        <div className="flex h-11 items-center justify-between border-b border-zinc-200 px-4 dark:border-zinc-800">
          <span className="font-mono text-xs text-zinc-500">Loading {runId}...</span>
          <button
            type="button"
            onClick={onBack}
            aria-label="Close trace drawer"
            className="rounded p-1 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="flex flex-1 items-center justify-center text-xs text-zinc-500">
          Loading trace waterfall...
        </div>
      </div>
    );
  }

  if (error || !detail) {
    return (
      <div className="flex flex-1 flex-col">
        <div className="flex h-11 items-center justify-between border-b border-zinc-200 px-4 dark:border-zinc-800">
          <span className="text-xs font-medium text-red-600 dark:text-red-400">
            Error loading trace
          </span>
          <button
            type="button"
            onClick={onBack}
            aria-label="Close trace drawer"
            className="rounded p-1 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="p-6 text-xs text-red-600 dark:text-red-400">{error}</div>
      </div>
    );
  }

  const { run, steps, evals } = detail;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Top LangSmith Drawer Header Bar */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-3 border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 dark:border-zinc-800">
        <div className="flex min-w-0 items-center gap-2.5">
          {/* Prev/Next Run Steppers (↑ / ↓) */}
          <div className="inline-flex h-8 items-center overflow-hidden rounded-lg border border-zinc-200 bg-white shadow-[0_1px_2px_rgba(0,0,0,0.03)] dark:border-zinc-800 dark:bg-zinc-900">
            <button
              type="button"
              disabled={!hasPrev}
              onClick={onPrevRun}
              title="Previous run (↑)"
              aria-label="Previous run"
              className="flex h-full w-7 items-center justify-center text-zinc-600 transition-colors hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              <ChevronUp className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              disabled={!hasNext}
              onClick={onNextRun}
              title="Next run (↓)"
              aria-label="Next run"
              className="flex h-full w-7 items-center justify-center border-l border-zinc-200 text-zinc-600 transition-colors hover:bg-zinc-100 disabled:opacity-30 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              <ChevronDown className="h-3.5 w-3.5" />
            </button>
          </div>

          <StatusDot status={run.status} />
          <h1 className="truncate text-[13.5px] font-semibold text-zinc-900 dark:text-zinc-100">
            {run.name}
          </h1>
          {run.reward !== null && (
            <span
              className={`font-mono-num shrink-0 rounded-full px-2.5 py-0.5 text-[11px] font-medium ring-1 ring-inset ${
                run.reward >= 0.5
                  ? 'bg-emerald-50 text-emerald-700 ring-emerald-600/20 dark:bg-emerald-950/50 dark:text-emerald-300 dark:ring-emerald-500/30'
                  : 'bg-red-50 text-red-700 ring-red-600/20 dark:bg-red-950/50 dark:text-red-300 dark:ring-red-500/30'
              }`}
            >
              Reward {run.reward.toFixed(2)}
            </span>
          )}
          {run.parent_run_id && (
            <button
              type="button"
              onClick={() => onOpenRun(run.parent_run_id!)}
              className="hidden shrink-0 items-center gap-1 rounded-full bg-zinc-100 px-2.5 py-0.5 font-mono text-[10.5px] text-zinc-600 ring-1 ring-inset ring-zinc-200 hover:bg-zinc-200/70 sm:inline-flex dark:bg-zinc-800 dark:text-zinc-300 dark:ring-zinc-700"
            >
              <GitBranch className="h-3 w-3" /> {run.parent_run_id}@{run.fork_step}
            </button>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {onCompareRun && (
            <button
              type="button"
              onClick={() => onCompareRun(runId)}
              className="btn-secondary"
            >
              <GitCompare className="h-3.5 w-3.5" /> Compare
            </button>
          )}
          <button
            type="button"
            disabled={steps.length === 0}
            onClick={openForkModal}
            className="btn-primary"
          >
            <GitBranch className="h-3.5 w-3.5" /> Fork #{selectedStep?.step_index ?? 0}
          </button>
          <div className="mx-0.5 h-4 w-px bg-zinc-200 dark:bg-zinc-800" />
          {onToggleFullscreen && (
            <button
              type="button"
              onClick={onToggleFullscreen}
              title={fullscreen ? 'Restore split drawer' : 'Expand full width'}
              aria-label={fullscreen ? 'Restore split drawer' : 'Expand full width'}
              className="btn-icon"
            >
              {fullscreen ? (
                <Minimize2 className="h-3.5 w-3.5" />
              ) : (
                <Maximize2 className="h-3.5 w-3.5" />
              )}
            </button>
          )}
          <button
            type="button"
            onClick={onBack}
            title="Close drawer (Esc)"
            aria-label="Close trace drawer"
            className="btn-icon"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </header>

      {/* Compact Inline Cache-Bust Notice Strip */}
      {cacheReport && cacheReport.bust_count > 0 && (
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-amber-500/25 bg-amber-50/70 px-4 py-1.5 text-[11.5px] text-amber-900 dark:bg-amber-950/25 dark:text-amber-200">
          <div className="flex items-center gap-2 truncate">
            <Flame className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
            <span className="truncate">
              <strong>{cacheReport.bust_count} KV cache busts</strong> (
              <code className="font-mono">{cacheReport.primary_cause}</code>) — wasted{' '}
              <span className="font-mono-num font-medium">
                {formatTokens(cacheReport.total_wasted_tokens)} tok (
                {formatCost(cacheReport.total_wasted_cost_usd)})
              </span>
            </span>
          </div>
          <button
            type="button"
            onClick={() => setTab('cache')}
            className="shrink-0 font-medium underline decoration-amber-500/60 underline-offset-2 hover:text-amber-950 dark:hover:text-amber-100"
          >
            Inspect forensics →
          </button>
        </div>
      )}

      {/* Edge-to-Edge Split Pane: Left Tree Waterfall + Right Trace Inspector */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Left Pane: LangSmith Run Tree Waterfall */}
        <section className="flex w-[300px] shrink-0 flex-col border-r border-zinc-200 bg-[var(--surface-subtle)] md:w-[330px] dark:border-zinc-800">
          <div className="flex h-8 shrink-0 items-center justify-between border-b border-zinc-200 px-3 text-[11px] text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
            <span className="font-medium tracking-wide uppercase">
              Trace Tree ({steps.length})
            </span>
            <span className="font-mono-num">{formatDuration(run.total_duration_ms)}</span>
          </div>

          <div className="flex-1 overflow-y-auto py-1">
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
                  className={`group block w-full px-3 py-2 text-left transition-colors ${
                    isSelected
                      ? 'border-l-2 border-l-teal-600 bg-zinc-200/75 dark:border-l-teal-400 dark:bg-zinc-800/80'
                      : 'border-l-2 border-l-transparent hover:bg-zinc-200/40 dark:hover:bg-zinc-800/40'
                  }`}
                >
                  <div
                    className="flex items-center justify-between gap-2"
                    style={{ paddingLeft: `${depth * 14}px` }}
                  >
                    <div
                      className={`flex min-w-0 items-center gap-1.5 ${
                        depth > 0 ? 'border-l border-zinc-300 pl-2.5 dark:border-zinc-700' : ''
                      }`}
                    >
                      <KindIcon kind={step.kind} isError={step.status === 'ERROR'} />
                      <span
                        className={`truncate text-[12.5px] ${
                          step.status === 'ERROR'
                            ? 'font-medium text-red-600 dark:text-red-400'
                            : isSelected
                              ? 'font-semibold text-zinc-950 dark:text-zinc-50'
                              : 'text-zinc-700 dark:text-zinc-300'
                        }`}
                      >
                        {step.tool_name ?? step.name}
                      </span>
                      {bust && (
                        <span className="shrink-0 rounded-full bg-amber-100 px-1.5 py-0.2 font-mono text-[9.5px] font-semibold text-amber-800 uppercase dark:bg-amber-950/70 dark:text-amber-300">
                          Bust
                        </span>
                      )}
                    </div>
                    <span className="font-mono-num shrink-0 text-[11px] text-zinc-500 dark:text-zinc-400">
                      {formatDuration(step.duration_ms)}
                    </span>
                  </div>

                  {/* Thin LangSmith-style Waterfall Bar */}
                  <div
                    className="mt-1 flex items-center gap-2"
                    style={{ paddingLeft: `${depth * 14 + (depth > 0 ? 9 : 0)}px` }}
                  >
                    <div className="relative h-[3px] flex-1 overflow-hidden rounded-full bg-zinc-200/80 dark:bg-zinc-800">
                      <div
                        className={`absolute top-0 h-full rounded-full ${
                          step.status === 'ERROR'
                            ? 'bg-red-500'
                            : bust
                              ? 'bg-amber-500'
                              : step.kind === 'LLM'
                                ? 'bg-teal-600 dark:bg-teal-400'
                                : 'bg-zinc-500 dark:bg-zinc-400'
                        }`}
                        style={{ left: `${bar.leftPct}%`, width: `${bar.widthPct}%` }}
                      />
                    </div>
                    {(step.input_tokens > 0 || step.output_tokens > 0) && (
                      <span className="font-mono-num shrink-0 text-[10px] text-zinc-500 dark:text-zinc-400">
                        {formatTokens(step.input_tokens)}→{formatTokens(step.output_tokens)}
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>

          {evals.length > 0 && (
            <div className="shrink-0 border-t border-zinc-200 px-3 py-2 dark:border-zinc-800">
              <div className="mb-1 text-[10px] font-medium tracking-wider text-zinc-500 uppercase">
                Feedback / Evals
              </div>
              <div className="space-y-1">
                {evals.map((ev) => (
                  <div key={ev.eval_id} className="flex items-center justify-between text-[11px]">
                    <span className="truncate text-zinc-700 dark:text-zinc-300">{ev.name}</span>
                    <span
                      className={`font-mono-num font-medium ${
                        ev.passed
                          ? 'text-emerald-700 dark:text-emerald-400'
                          : 'text-red-600 dark:text-red-400'
                      }`}
                    >
                      {ev.score.toFixed(2)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        {/* Right Pane: Metadata Strip + Underline Tabs + Payload Inspector */}
        <section className="flex min-w-0 flex-1 flex-col overflow-hidden bg-[var(--surface-canvas)]">
          {/* Compact Step Metadata Strip */}
          {selectedStep && (
            <div className="font-mono-num flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-zinc-200 px-4 py-1.5 text-[11px] text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
              <span className="font-semibold text-zinc-800 dark:text-zinc-200">
                #{selectedStep.step_index} {selectedStep.kind}
              </span>
              {selectedStep.model && <span>model: {selectedStep.model}</span>}
              <span>latency: {formatDuration(selectedStep.duration_ms)}</span>
              {(selectedStep.input_tokens > 0 || selectedStep.output_tokens > 0) && (
                <span>
                  tokens: {formatTokens(selectedStep.input_tokens)}→
                  {formatTokens(selectedStep.output_tokens)} (
                  {selectedStep.input_tokens > 0
                    ? Math.round((selectedStep.cached_tokens / selectedStep.input_tokens) * 100)
                    : 0}
                  % cached)
                </span>
              )}
              {selectedStep.cost_usd > 0 && <span>cost: {formatCost(selectedStep.cost_usd)}</span>}
              {selectedStep.prefix_hash && (
                <span>prefix: {selectedStep.prefix_hash.slice(0, 10)}</span>
              )}
            </div>
          )}

          {/* Crisp Underline Tab Bar */}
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
            className="flex h-9 shrink-0 items-center gap-1 border-b border-zinc-200 px-4 dark:border-zinc-800"
          >
            {(
              [
                { id: 'messages', label: 'Run' },
                { id: 'tools', label: `Tool Calls (${selectedStep?.tool_calls.length ?? 0})` },
                { id: 'tokens', label: `Tokens (${selectedStep?.token_ids?.length ?? 0})` },
                { id: 'cache', label: `Cache (${cacheReport?.bust_count ?? 0})` },
                { id: 'raw', label: 'Raw JSON' },
              ] as const
            ).map((t) => {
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
                  className={`h-full border-b-2 px-2.5 text-[12px] font-medium transition-colors ${
                    active
                      ? 'border-teal-600 text-zinc-950 dark:border-teal-400 dark:text-zinc-50'
                      : 'border-transparent text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200'
                  }`}
                >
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
              <div className="py-12 text-center text-xs text-zinc-500">
                No steps recorded for this run.
              </div>
            ) : (
              <>
                {tab === 'messages' && <MessagesTab step={selectedStep} />}
                {tab === 'tools' && <ToolCallsTab step={selectedStep} />}
                {tab === 'tokens' && <TokensTab step={selectedStep} />}
                {tab === 'raw' && (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-zinc-500">
                        <Code2 className="h-3.5 w-3.5" /> Span Payload ({selectedStep.span_id})
                      </span>
                      <button
                        type="button"
                        onClick={() => void handleCopyJson()}
                        className="inline-flex h-6 items-center gap-1 rounded border border-zinc-200 px-2 text-[11px] text-zinc-600 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                      >
                        {copied ? (
                          <Check className="h-3 w-3 text-emerald-600" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        {copied ? 'Copied' : 'Copy'}
                      </button>
                    </div>
                    <JsonHighlight value={selectedStep} maxHeightClass="max-h-[68vh]" />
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
          if (e.target === forkDialogRef.current) closeForkModal();
        }}
        className="m-auto w-full max-w-md rounded-lg border border-zinc-200 bg-white p-0 text-zinc-900 shadow-lg dark:border-zinc-800 dark:bg-[#111113] dark:text-zinc-100"
      >
        <div className="flex h-11 items-center justify-between border-b border-zinc-200 px-4 dark:border-zinc-800">
          <h2 id="fork-dialog-title" className="flex items-center gap-2 text-[13px] font-semibold">
            <GitBranch className="h-3.5 w-3.5 text-teal-600 dark:text-teal-400" />
            Zero-Copy CoW Fork
          </h2>
          <button
            type="button"
            onClick={closeForkModal}
            aria-label="Close dialog"
            className="rounded p-1 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="p-4">
          {!forkResult ? (
            <form onSubmit={handleConfirmFork} className="space-y-3.5">
              <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                Branches <code className="font-mono text-zinc-900 dark:text-zinc-100">{runId}</code>{' '}
                with <strong>0 extra prefix bytes</strong> by referencing the parent&apos;s BLAKE3
                prefix blocks and generating tool replay cassettes.
              </p>
              <div>
                <label
                  htmlFor="fork-step-select"
                  className="mb-1 block text-[11.5px] font-medium text-zinc-700 dark:text-zinc-300"
                >
                  Fork at Step Index
                </label>
                <select
                  id="fork-step-select"
                  value={forkStep}
                  onChange={(e) => setForkStep(Number(e.target.value))}
                  className="h-8 w-full rounded-md border border-zinc-200 bg-transparent px-2.5 text-xs text-zinc-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
                >
                  {steps.map((s) => (
                    <option key={s.span_id} value={s.step_index}>
                      #{s.step_index} — {s.kind}: {s.tool_name ?? s.name} ({s.status})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label
                  htmlFor="fork-child-id"
                  className="mb-1 block text-[11.5px] font-medium text-zinc-700 dark:text-zinc-300"
                >
                  Child Run ID (optional)
                </label>
                <input
                  id="fork-child-id"
                  type="text"
                  value={forkChildId}
                  onChange={(e) => setForkChildId(e.target.value)}
                  placeholder="auto-generated if blank"
                  className="h-8 w-full rounded-md border border-zinc-200 bg-transparent px-2.5 font-mono text-xs text-zinc-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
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
                  className="h-7 rounded-md border border-zinc-200 px-3 text-xs font-medium text-zinc-600 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={forking}
                  className="h-7 rounded-md bg-zinc-900 px-3 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
                >
                  {forking ? 'Forking...' : 'Create Fork'}
                </button>
              </div>
            </form>
          ) : (
            <div className="space-y-3 text-xs">
              <div className="rounded-md border border-emerald-500/30 bg-emerald-50/50 p-3 text-emerald-900 dark:bg-emerald-950/30 dark:text-emerald-200">
                Created fork{' '}
                <code className="font-mono font-semibold">{forkResult.fork.child_run_id}</code> at
                step #{forkResult.fork.fork_step}.
              </div>
              <div className="grid grid-cols-2 divide-x divide-zinc-200 rounded-md border border-zinc-200 dark:divide-zinc-800 dark:border-zinc-800">
                <div className="p-2.5">
                  <div className="text-[11px] text-zinc-500">Reconstructed Messages</div>
                  <div className="font-mono-num text-sm font-semibold">
                    {forkResult.reconstructed_messages.length}
                  </div>
                </div>
                <div className="p-2.5">
                  <div className="text-[11px] text-zinc-500">Tool Cassettes</div>
                  <div className="font-mono-num text-sm font-semibold">
                    {forkResult.tool_cassettes.length}
                  </div>
                </div>
              </div>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={closeForkModal}
                  className="h-7 rounded-md border border-zinc-200 px-3 font-medium text-zinc-600 dark:border-zinc-700 dark:text-zinc-300"
                >
                  Close
                </button>
                <button
                  type="button"
                  onClick={() => {
                    closeForkModal();
                    onOpenRun(forkResult.fork.child_run_id);
                  }}
                  className="h-7 rounded-md bg-zinc-900 px-3 font-medium text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-950"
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

function KindIcon({ kind, isError }: { kind: string; isError: boolean }) {
  const cls = isError
    ? 'h-3 w-3 shrink-0 text-red-500'
    : kind === 'LLM'
      ? 'h-3 w-3 shrink-0 text-teal-600 dark:text-teal-400'
      : 'h-3 w-3 shrink-0 text-zinc-500 dark:text-zinc-400';
  if (kind === 'LLM') return <Sparkles className={cls} />;
  if (kind === 'TOOL' || kind === 'MCP') return <Wrench className={cls} />;
  return <Cpu className={cls} />;
}

function MessagesTab({ step }: { step: StepRecord }) {
  const [expandedMap, setExpandedMap] = useState<Record<number, boolean>>({});

  useEffect(() => {
    setExpandedMap({});
  }, [step.span_id]);

  const roleLabel = (role: string) => {
    const r = role.toLowerCase();
    if (r === 'user') return 'Human';
    if (r === 'assistant') return 'AI';
    if (r === 'system' || r === 'developer') return 'System';
    if (r === 'tool') return 'Tool';
    return role;
  };

  return (
    <div className="space-y-4">
      {step.error_message && (
        <div className="overflow-hidden rounded-lg border border-red-500/30 bg-red-50/50 dark:bg-red-950/20">
          <div className="border-b border-red-500/20 px-3.5 py-2 text-[11px] font-semibold text-red-700 uppercase dark:text-red-400">
            Error
          </div>
          <pre className="font-mono-num overflow-x-auto p-3.5 whitespace-pre-wrap text-[12px] leading-relaxed text-red-800 dark:text-red-300">
            {step.error_message}
          </pre>
        </div>
      )}

      {/* Input Section */}
      {step.input_messages.length > 0 ? (
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold tracking-wider text-zinc-500 uppercase">
              Input · {step.input_messages.length} Messages (Merkle Reconstructed)
            </span>
          </div>
          <div className="divide-y divide-zinc-200 overflow-hidden rounded-lg border border-zinc-200 dark:divide-zinc-800 dark:border-zinc-800">
            {step.input_messages.map((m, i) => {
              const isLong = m.content.length > 360;
              const isExpanded = Boolean(expandedMap[i]);
              const shownContent =
                isLong && !isExpanded
                  ? `${m.content.slice(0, 360).replace(/\s+\S*$/, '').trimEnd()}…`
                  : m.content;
              return (
                <div key={i} className="bg-[var(--surface-canvas)]">
                  <div className="flex items-center justify-between bg-[var(--surface-subtle)] px-3.5 py-2 text-[11.5px]">
                    <span className="font-semibold text-zinc-700 dark:text-zinc-300">
                      {roleLabel(m.role)}
                      {m.name ? (
                        <span className="ml-1.5 font-mono text-[11px] font-normal text-zinc-500">
                          ({m.name})
                        </span>
                      ) : null}
                    </span>
                    <div className="flex items-center gap-2.5">
                      {isLong && (
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedMap((prev) => ({ ...prev, [i]: !prev[i] }))
                          }
                          className="text-[11px] font-medium text-teal-700 hover:underline dark:text-teal-400"
                        >
                          {isExpanded ? 'Collapse' : `Show full (${m.content.length} chars)`}
                        </button>
                      )}
                      {step.block_hashes[i] && (
                        <span className="font-mono text-[10.5px] text-zinc-400 dark:text-zinc-500">
                          #{i} · {step.block_hashes[i].slice(0, 10)}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="space-y-2 p-3.5">
                    {shownContent && (
                      <pre className="font-mono-num whitespace-pre-wrap text-[12px] leading-[1.6] text-zinc-800 dark:text-zinc-200">
                        {shownContent}
                      </pre>
                    )}
                    {m.tool_calls && m.tool_calls.length > 0 && (
                      <div className="space-y-1.5">
                        {m.tool_calls.map((tc, j) => (
                          <div
                            key={`${tc.id}-${j}`}
                            className="rounded-md border border-zinc-200 bg-zinc-50 px-3 py-2 font-mono text-[11.5px] dark:border-zinc-800 dark:bg-zinc-900/60"
                          >
                            <span className="font-semibold text-teal-700 dark:text-teal-400">
                              {tc.name}
                            </span>
                            <span className="text-zinc-500">({JSON.stringify(tc.arguments)})</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : step.input_text ? (
        <div className="space-y-1.5">
          <div className="text-[11px] font-semibold tracking-wider text-zinc-500 uppercase">
            Input
          </div>
          <pre className="font-mono-num overflow-x-auto rounded-lg border border-zinc-200 bg-[var(--surface-subtle)] p-3.5 whitespace-pre-wrap text-[12px] leading-[1.6] text-zinc-800 dark:border-zinc-800 dark:text-zinc-200">
            {step.input_text}
          </pre>
        </div>
      ) : null}

      {/* Output Section */}
      {step.output_text && (
        <div className="space-y-1.5">
          <div className="text-[11px] font-semibold tracking-wider text-zinc-500 uppercase">
            Output
          </div>
          <div className="overflow-hidden rounded-lg border border-zinc-200 dark:border-zinc-800">
            <div className="bg-[var(--surface-subtle)] px-3.5 py-2 text-[11.5px] font-semibold text-teal-700 dark:text-teal-400">
              {step.kind === 'LLM' ? 'AI Response' : 'Tool Result'}
            </div>
            <pre className="font-mono-num overflow-x-auto p-3.5 whitespace-pre-wrap text-[12px] leading-[1.6] text-zinc-900 dark:text-zinc-100">
              {step.output_text}
            </pre>
          </div>
        </div>
      )}

      {!step.error_message &&
        step.input_messages.length === 0 &&
        !step.input_text &&
        !step.output_text && (
          <div className="py-10 text-center text-xs text-zinc-500">
            No input messages or text payload recorded for step #{step.step_index}.
          </div>
        )}
    </div>
  );
}

function ToolCallsTab({ step }: { step: StepRecord }) {
  if (step.tool_calls.length === 0) {
    return (
      <div className="py-10 text-center text-xs text-zinc-500">
        No tool calls emitted on step #{step.step_index}.
      </div>
    );
  }
  return (
    <div className="space-y-3">
      {step.tool_calls.map((tc, idx) => (
        <div
          key={`${tc.id}-${idx}`}
          className="overflow-hidden rounded-md border border-zinc-200 dark:border-zinc-800"
        >
          <div className="flex items-center justify-between border-b border-zinc-200 bg-[var(--surface-subtle)] px-3 py-1.5 text-xs dark:border-zinc-800">
            <span className="inline-flex items-center gap-1.5 font-mono font-semibold text-teal-700 dark:text-teal-400">
              <Wrench className="h-3 w-3" /> {tc.name}
            </span>
            <span className="font-mono text-[10.5px] text-zinc-500">{tc.id}</span>
          </div>
          <div className="p-2">
            <JsonHighlight value={tc.arguments} maxHeightClass="max-h-72" />
          </div>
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
      <div className="py-10 text-center text-xs text-zinc-500">
        No exact RL <code>token_ids</code> captured for this step.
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
      <div className="font-mono-num flex flex-wrap items-center gap-4 rounded-md border border-zinc-200 bg-[var(--surface-subtle)] px-3 py-2 text-[11.5px] dark:border-zinc-800">
        <span>
          <strong>{step.token_ids.length}</strong> exact token IDs (0% drift)
        </span>
        {hasMask && (
          <>
            <span className="text-teal-700 dark:text-teal-400">
              trained (mask=1): {trainedCount}
            </span>
            <span className="text-zinc-500">
              masked (mask=0): {step.token_ids.length - trainedCount}
            </span>
          </>
        )}
      </div>
      <div className="flex flex-wrap gap-1">
        {slice.map((tid, i) => {
          const active = isTrained(i);
          const lp = lps[i];
          const hasLp = typeof lp === 'number' && Number.isFinite(lp);
          return (
            <div
              key={i}
              title={`pos=${i} token_id=${tid} logprob=${hasLp ? lp.toFixed(4) : 'n/a'} loss_mask=${active ? 1 : 0}`}
              className={`font-mono-num rounded border px-1.5 py-0.5 text-[11px] ${
                active
                  ? 'border-teal-500/40 bg-teal-50/60 text-teal-900 dark:bg-teal-950/30 dark:text-teal-200'
                  : 'border-zinc-200 bg-zinc-50 text-zinc-500 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-400'
              }`}
            >
              <span className="font-medium">{tid}</span>
              {hasLp && <span className="ml-1 text-[10px] opacity-65">{lp.toFixed(2)}</span>}
            </div>
          );
        })}
      </div>
      {step.token_ids.length > visibleCount && (
        <div className="flex items-center justify-between pt-1 text-xs text-zinc-500">
          <span>
            Showing {visibleCount} / {step.token_ids.length} tokens
          </span>
          <button
            type="button"
            onClick={() => setVisibleCount((n) => n + TOKENS_PAGE_SIZE)}
            className="h-7 rounded-md border border-zinc-200 px-2.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-200 dark:hover:bg-zinc-800"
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
      <div className="py-10 text-center text-xs text-zinc-500">
        No multi-turn LLM prompt history available for cache analysis.
      </div>
    );
  }
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-4 divide-x divide-zinc-200 rounded-md border border-zinc-200 bg-[var(--surface-subtle)] dark:divide-zinc-800 dark:border-zinc-800">
        <div className="px-3 py-2">
          <div className="text-[10.5px] text-zinc-500">LLM Turns</div>
          <div className="font-mono-num text-sm font-semibold">{report.total_llm_turns}</div>
        </div>
        <div className="px-3 py-2">
          <div className="text-[10.5px] text-zinc-500">Hit Rate</div>
          <div className="font-mono-num text-sm font-semibold text-teal-700 dark:text-teal-400">
            {(report.cache_hit_rate * 100).toFixed(1)}%
          </div>
        </div>
        <div className="px-3 py-2">
          <div className="text-[10.5px] text-zinc-500">Busts</div>
          <div className="font-mono-num text-sm font-semibold text-amber-600 dark:text-amber-400">
            {report.bust_count}
          </div>
        </div>
        <div className="px-3 py-2">
          <div className="text-[10.5px] text-zinc-500">Wasted Cost</div>
          <div className="font-mono-num text-sm font-semibold text-red-600 dark:text-red-400">
            {formatCost(report.total_wasted_cost_usd)}
          </div>
        </div>
      </div>

      <div className="divide-y divide-zinc-200 overflow-hidden rounded-md border border-zinc-200 dark:divide-zinc-800 dark:border-zinc-800">
        {report.turns.map((t) => (
          <div
            key={t.span_id}
            className={`px-3.5 py-2.5 text-xs ${
              t.busted ? 'bg-amber-50/40 dark:bg-amber-950/15' : ''
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] font-semibold">Step #{t.step_index}</span>
                <code
                  className={`rounded border px-1.5 py-0.2 font-mono text-[10.5px] ${
                    t.busted
                      ? 'border-amber-500/40 text-amber-700 dark:text-amber-300'
                      : 'border-zinc-200 text-zinc-600 dark:border-zinc-700 dark:text-zinc-400'
                  }`}
                >
                  {t.cause}
                </code>
              </div>
              <span className="font-mono-num text-[11px] text-zinc-500">
                {formatTokens(t.cached_tokens)}/{formatTokens(t.input_tokens)} cached
                {t.wasted_tokens > 0 && (
                  <span className="ml-2 font-medium text-red-600 dark:text-red-400">
                    -{formatTokens(t.wasted_tokens)} ({formatCost(t.wasted_cost_usd)})
                  </span>
                )}
              </span>
            </div>
            <p className="mt-1 text-[11.5px] text-zinc-600 dark:text-zinc-400">{t.explanation}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
