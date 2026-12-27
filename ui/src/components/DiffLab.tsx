import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  GitCompare,
  Sparkles,
  Wrench,
} from 'lucide-react';
import {
  fetchDiff,
  fetchTopErrors,
  formatCost,
  formatDuration,
  formatTokens,
} from '../api';
import type { DiffRow, DiffStepSide, ErrorCluster, RunSummary, TrajectoryDiff } from '../types';
import { StatusPill } from './RunsExplorer';

interface DiffLabProps {
  runs: RunSummary[];
  initialPair?: [string, string] | null;
  onOpenRun: (runId: string) => void;
}

function pickDefaultPair(runs: RunSummary[]): [string, string] {
  if (runs.length < 2) return [runs[0]?.run_id ?? '', ''];
  const byTask = new Map<string, RunSummary[]>();
  for (const r of runs) {
    if (r.task_id) {
      const list = byTask.get(r.task_id) ?? [];
      list.push(r);
      byTask.set(r.task_id, list);
    }
  }
  for (const group of byTask.values()) {
    const pass = group.find((r) => r.status === 'OK');
    const fail = group.find((r) => r.status === 'ERROR');
    if (pass && fail) return [pass.run_id, fail.run_id];
  }
  return [runs[0].run_id, runs[1].run_id];
}

export function DiffLab({ runs, initialPair, onOpenRun }: DiffLabProps) {
  const defaultPair = useMemo(() => pickDefaultPair(runs), [runs]);
  const [runA, setRunA] = useState<string>(initialPair?.[0] ?? defaultPair[0]);
  const [runB, setRunB] = useState<string>(initialPair?.[1] ?? defaultPair[1]);

  const [diff, setDiff] = useState<TrajectoryDiff | null>(null);
  const [diffLoading, setDiffLoading] = useState(false);
  const [diffError, setDiffError] = useState<string | null>(null);

  const [datasetFilter, setDatasetFilter] = useState('');
  const [clusters, setClusters] = useState<ErrorCluster[]>([]);
  const [clustersLoading, setClustersLoading] = useState(true);
  const [clustersError, setClustersError] = useState<string | null>(null);

  const diffReqRef = useRef(0);
  const errReqRef = useRef(0);

  const runIds = useMemo(() => new Set(runs.map((r) => r.run_id)), [runs]);

  useEffect(() => {
    if (initialPair) {
      setRunA(initialPair[0]);
      setRunB(initialPair[1]);
    }
  }, [initialPair]);

  useEffect(() => {
    if (runs.length === 0) {
      setRunA('');
      setRunB('');
      return;
    }
    if ((!runA || !runB) && defaultPair[0] && defaultPair[1]) {
      setRunA((prev) => prev || defaultPair[0]);
      setRunB((prev) => prev || defaultPair[1]);
    }
  }, [defaultPair, runA, runB, runs.length]);

  useEffect(() => {
    const reqId = ++diffReqRef.current;
    if (!runA || !runB) {
      setDiff(null);
      setDiffError(null);
      setDiffLoading(false);
      return;
    }
    setDiffLoading(true);
    setDiffError(null);
    fetchDiff(runA, runB)
      .then((res) => {
        if (reqId === diffReqRef.current) setDiff(res);
      })
      .catch((e) => {
        if (reqId === diffReqRef.current) {
          setDiff(null);
          setDiffError(e instanceof Error ? e.message : String(e));
        }
      })
      .finally(() => {
        if (reqId === diffReqRef.current) setDiffLoading(false);
      });
  }, [runA, runB]);

  useEffect(() => {
    const reqId = ++errReqRef.current;
    setClustersLoading(true);
    setClustersError(null);
    fetchTopErrors({ dataset: datasetFilter || undefined, limit: 25 })
      .then((res) => {
        if (reqId === errReqRef.current) setClusters(res.clusters);
      })
      .catch((e) => {
        if (reqId === errReqRef.current) {
          setClustersError(e instanceof Error ? e.message : String(e));
        }
      })
      .finally(() => {
        if (reqId === errReqRef.current) setClustersLoading(false);
      });
  }, [datasetFilter]);

  const datasets = useMemo(() => {
    const s = new Set<string>();
    for (const r of runs) if (r.dataset) s.add(r.dataset);
    return Array.from(s).sort();
  }, [runs]);

  const deltaAccent = (v: number): 'red' | 'emerald' | 'slate' =>
    v > 0 ? 'red' : v < 0 ? 'emerald' : 'slate';

  return (
    <div className="space-y-5">
      {/* Header & Run Pickers */}
      <header className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h1 className="flex items-center gap-2 text-base font-semibold text-slate-900 dark:text-white">
              <GitCompare className="h-4 w-4 text-blue-600 dark:text-blue-400" />
              Side-by-Side Trajectory Diff &amp; Divergence Lab
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              LCS-aligned step diff between any two rollouts to pinpoint the exact divergence step,
              tool call mutation, and cost/latency delta.
            </p>
          </div>
          <button
            type="button"
            disabled={!runA || !runB}
            onClick={() => {
              const a = runA;
              setRunA(runB);
              setRunB(a);
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <ArrowLeftRight className="h-3.5 w-3.5" /> Swap A / B
          </button>
        </div>

        {runs.length < 2 ? (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-800/40 dark:text-slate-400">
            Ingest at least 2 trajectories to compare runs side by side.
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <div>
              <label
                htmlFor="diff-run-a"
                className="mb-1 block text-[11px] font-semibold tracking-wide text-slate-500 uppercase dark:text-slate-400"
              >
                Left — Baseline (Run A)
              </label>
              <select
                id="diff-run-a"
                value={runA}
                onChange={(e) => setRunA(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                <option value="" disabled>
                  Select baseline run...
                </option>
                {runA && !runIds.has(runA) && <option value={runA}>{runA}</option>}
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    [{r.status}] {r.name} ({r.run_id}) — {r.step_count} steps
                    {r.reward !== null ? ` • r=${r.reward.toFixed(2)}` : ''}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label
                htmlFor="diff-run-b"
                className="mb-1 block text-[11px] font-semibold tracking-wide text-slate-500 uppercase dark:text-slate-400"
              >
                Right — Comparison (Run B)
              </label>
              <select
                id="diff-run-b"
                value={runB}
                onChange={(e) => setRunB(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:border-blue-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                <option value="" disabled>
                  Select comparison run...
                </option>
                {runB && !runIds.has(runB) && <option value={runB}>{runB}</option>}
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    [{r.status}] {r.name} ({r.run_id}) — {r.step_count} steps
                    {r.reward !== null ? ` • r=${r.reward.toFixed(2)}` : ''}
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}
      </header>

      {/* Diff Summary & Divergence Callout */}
      {diffError && (
        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-red-50 p-4 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300"
        >
          {diffError}
        </div>
      )}

      {diffLoading ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
          Computing LCS trajectory alignment...
        </div>
      ) : diff ? (
        <section className="space-y-4">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-6">
            <DeltaStat
              label="First Divergence"
              value={
                diff.first_divergence_row !== null
                  ? `Row #${diff.first_divergence_row}`
                  : 'Identical'
              }
              accent={diff.first_divergence_row !== null ? 'amber' : 'emerald'}
            />
            <DeltaStat label="Equal Steps" value={String(diff.equal_steps)} accent="emerald" />
            <DeltaStat
              label="Modified / + / -"
              value={`${diff.modified_steps} / +${diff.inserted_steps} / -${diff.deleted_steps}`}
              accent={
                diff.modified_steps + diff.inserted_steps + diff.deleted_steps > 0
                  ? 'amber'
                  : 'slate'
              }
            />
            <DeltaStat
              label="Token Delta (B-A)"
              value={`${diff.token_delta > 0 ? '+' : ''}${formatTokens(diff.token_delta)}`}
              accent={deltaAccent(diff.token_delta)}
            />
            <DeltaStat
              label="Cost Delta (B-A)"
              value={`${diff.cost_delta_usd > 0 ? '+' : ''}${formatCost(diff.cost_delta_usd)}`}
              accent={deltaAccent(diff.cost_delta_usd)}
            />
            <DeltaStat
              label="Latency Delta (B-A)"
              value={`${diff.duration_delta_ms > 0 ? '+' : ''}${formatDuration(diff.duration_delta_ms)}`}
              accent={deltaAccent(diff.duration_delta_ms)}
            />
          </div>

          {diff.first_divergence_row !== null && diff.rows[diff.first_divergence_row] && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-4 py-2.5 text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
                <span>
                  <strong>Divergence pinpointed at Row #{diff.first_divergence_row}</strong> (
                  <code>{diff.rows[diff.first_divergence_row].op}</code>):{' '}
                  {diff.rows[diff.first_divergence_row].detail}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => onOpenRun(diff.run_a.run_id)}
                  className="rounded-md bg-white px-2.5 py-1 font-mono text-[11px] font-medium text-slate-700 ring-1 ring-slate-200 hover:bg-slate-50 dark:bg-slate-900 dark:text-slate-200 dark:ring-slate-700"
                >
                  Open Run A
                </button>
                <button
                  type="button"
                  onClick={() => onOpenRun(diff.run_b.run_id)}
                  className="rounded-md bg-white px-2.5 py-1 font-mono text-[11px] font-medium text-slate-700 ring-1 ring-slate-200 hover:bg-slate-50 dark:bg-slate-900 dark:text-slate-200 dark:ring-slate-700"
                >
                  Open Run B
                </button>
              </div>
            </div>
          )}

          {/* Side-by-Side LCS Table */}
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
            <div
              tabIndex={0}
              role="region"
              aria-label="LCS side-by-side step diff"
              className="overflow-x-auto"
            >
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/80 text-[11px] font-semibold tracking-wide text-slate-500 uppercase dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-400">
                    <th scope="col" className="w-12 px-3 py-2">
                      Row
                    </th>
                    <th scope="col" className="w-24 px-3 py-2">
                      Op
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Run A: {diff.run_a.name}
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Run B: {diff.run_b.name}
                    </th>
                    <th scope="col" className="w-56 px-3 py-2">
                      Diagnostic
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                  {diff.rows.map((row, idx) => (
                    <DiffTableRow
                      key={idx}
                      idx={idx}
                      row={row}
                      isFirstDiv={idx === diff.first_divergence_row}
                    />
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      ) : null}

      {/* Cohort Failure Clustering (Top Errors) */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-3 dark:border-slate-800 dark:bg-slate-800/40">
          <div>
            <h2 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-white">
              <AlertTriangle className="h-4 w-4 text-red-500" />
              Cohort Failure Clustering (TOP ERRORS)
            </h2>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Normalized error signatures ranked by failing run impact across your evaluation cohort.
            </p>
          </div>
          <select
            aria-label="Filter error clusters by dataset"
            value={datasetFilter}
            onChange={(e) => setDatasetFilter(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
          >
            <option value="">All Datasets</option>
            {datasets.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </div>

        {clustersError ? (
          <div role="alert" className="p-4 text-xs text-red-600 dark:text-red-400">
            {clustersError}
          </div>
        ) : clustersLoading ? (
          <div className="p-6 text-center text-xs text-slate-500 dark:text-slate-400">
            Clustering failure traces...
          </div>
        ) : clusters.length === 0 ? (
          <div className="flex items-center justify-center gap-2 p-6 text-xs text-emerald-600 dark:text-emerald-400">
            <CheckCircle2 className="h-4 w-4" /> Zero failing tool clusters detected.
          </div>
        ) : (
          <div tabIndex={0} role="region" aria-label="Top error clusters table" className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/60 text-[11px] font-semibold text-slate-500 uppercase dark:border-slate-800 dark:bg-slate-800/30 dark:text-slate-400">
                  <th scope="col" className="px-4 py-2">
                    Tool / Step
                  </th>
                  <th scope="col" className="px-3 py-2">
                    Normalized Error Signature
                  </th>
                  <th scope="col" className="px-3 py-2 text-right">
                    Hits
                  </th>
                  <th scope="col" className="px-3 py-2 text-right">
                    Fail / Pass Runs
                  </th>
                  <th scope="col" className="w-36 px-3 py-2">
                    Fail Share
                  </th>
                  <th scope="col" className="px-4 py-2">
                    Sample Runs
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {clusters.map((c, idx) => {
                  const pct = Math.round(c.failing_run_rate * 100);
                  return (
                    <tr
                      key={`${c.tool_name}-${idx}`}
                      className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40"
                    >
                      <td className="px-4 py-2.5">
                        <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                          <Wrench className="h-3 w-3 text-slate-500 dark:text-slate-400" />
                          {c.tool_name}
                        </span>
                      </td>
                      <td className="max-w-md px-3 py-2.5 font-mono text-[11px] text-red-700 dark:text-red-300">
                        <div className="truncate" title={c.error_signature}>
                          {c.error_signature}
                        </div>
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-right font-medium text-slate-700 dark:text-slate-200">
                        {c.occurrence_count}
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-right">
                        <span className="font-semibold text-red-600 dark:text-red-400">
                          {c.failing_run_count}
                        </span>{' '}
                        /{' '}
                        <span className="text-emerald-600 dark:text-emerald-400">
                          {c.passing_run_count}
                        </span>
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                            <div
                              className="h-full rounded-full bg-red-500"
                              style={{ width: `${Math.min(100, pct)}%` }}
                            />
                          </div>
                          <span className="font-mono-num w-9 text-right text-[11px] text-slate-500 dark:text-slate-400">
                            {pct}%
                          </span>
                        </div>
                      </td>
                      <td className="px-4 py-2.5">
                        <div className="flex flex-wrap gap-1">
                          {c.sample_run_ids.map((rid) => (
                            <button
                              key={rid}
                              type="button"
                              onClick={() => onOpenRun(rid)}
                              className="rounded bg-blue-50 px-1.5 py-0.5 font-mono text-[10px] font-medium text-blue-700 hover:bg-blue-100 focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:outline-none dark:bg-blue-950/60 dark:text-blue-300"
                            >
                              {rid}
                            </button>
                          ))}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

function DiffTableRow({
  idx,
  row,
  isFirstDiv,
}: {
  idx: number;
  row: DiffRow;
  isFirstDiv: boolean;
}) {
  const rowBg =
    row.op === 'MODIFIED'
      ? 'bg-amber-50/50 dark:bg-amber-950/20'
      : row.op === 'INSERT'
        ? 'bg-emerald-50/40 dark:bg-emerald-950/20'
        : row.op === 'DELETE'
          ? 'bg-red-50/40 dark:bg-red-950/20'
          : '';
  const opBadge =
    row.op === 'EQUAL'
      ? 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
      : row.op === 'MODIFIED'
        ? 'bg-amber-100 text-amber-800 dark:bg-amber-900/70 dark:text-amber-200'
        : row.op === 'INSERT'
          ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/70 dark:text-emerald-200'
          : 'bg-red-100 text-red-800 dark:bg-red-900/70 dark:text-red-200';

  return (
    <tr className={`${rowBg} ${isFirstDiv ? 'ring-2 ring-inset ring-amber-400/70' : ''}`}>
      <td className="font-mono-num px-3 py-2.5 align-top text-slate-500 dark:text-slate-400">
        #{idx}
      </td>
      <td className="px-3 py-2.5 align-top">
        <span
          className={`inline-block rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${opBadge}`}
        >
          {row.op}
        </span>
        {isFirstDiv && (
          <div className="mt-1 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
            1st diverge
          </div>
        )}
      </td>
      <td className="px-3 py-2.5 align-top">
        <StepCell side={row.left} />
      </td>
      <td className="px-3 py-2.5 align-top">
        <StepCell side={row.right} />
      </td>
      <td className="px-3 py-2.5 align-top text-[11px] text-slate-600 dark:text-slate-300">
        {row.detail}
      </td>
    </tr>
  );
}

function StepCell({ side }: { side: DiffStepSide | null }) {
  if (!side) {
    return (
      <span className="font-mono text-[11px] text-slate-500 italic dark:text-slate-400">
        — (absent)
      </span>
    );
  }
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
          #{side.step_index}
        </span>
        <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
          {side.kind}
        </span>
        <span className="font-medium text-slate-900 dark:text-slate-100">
          {side.tool_name ?? side.name}
        </span>
        <StatusPill status={side.status} />
      </div>
      {side.input_preview && (
        <div
          title={side.input_preview}
          className="max-w-md truncate font-mono text-[11px] text-slate-500 dark:text-slate-400"
        >
          in: {side.input_preview}
        </div>
      )}
      {side.tool_calls && side.tool_calls.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {side.tool_calls.map((tc, i) => {
            const label = `${tc.name}(${JSON.stringify(tc.arguments)})`;
            return (
              <span
                key={`${tc.id}-${i}`}
                title={label}
                className="max-w-xs truncate rounded bg-blue-50 px-1.5 py-0.5 font-mono text-[10px] text-blue-700 dark:bg-blue-950/60 dark:text-blue-300"
              >
                {label}
              </span>
            );
          })}
        </div>
      )}
      {side.output_preview && (
        <div
          title={side.output_preview}
          className="max-w-md truncate font-mono text-[11px] text-slate-700 dark:text-slate-300"
        >
          {side.output_preview}
        </div>
      )}
      {side.error_message && side.error_message !== side.output_preview && (
        <div
          title={side.error_message}
          className="max-w-md truncate font-mono text-[11px] text-red-600 dark:text-red-400"
        >
          err: {side.error_message}
        </div>
      )}
      <div className="font-mono-num text-[10px] text-slate-500 dark:text-slate-400">
        {formatTokens(side.input_tokens)}→{formatTokens(side.output_tokens)} tok •{' '}
        {formatDuration(side.duration_ms)}
      </div>
    </div>
  );
}

function DeltaStat({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent: 'emerald' | 'amber' | 'red' | 'slate';
}) {
  const cls =
    accent === 'emerald'
      ? 'text-emerald-700 dark:text-emerald-400'
      : accent === 'amber'
        ? 'text-amber-700 dark:text-amber-400'
        : accent === 'red'
          ? 'text-red-700 dark:text-red-400'
          : 'text-slate-900 dark:text-white';
  return (
    <div className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
      <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">{label}</div>
      <div className={`font-mono-num mt-0.5 text-base font-semibold ${cls}`}>{value}</div>
    </div>
  );
}
