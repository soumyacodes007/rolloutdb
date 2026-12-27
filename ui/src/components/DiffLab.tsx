import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeftRight, CheckCircle2, Wrench } from 'lucide-react';
import {
  fetchDiff,
  fetchTopErrors,
  formatCost,
  formatDuration,
  formatTokens,
} from '../api';
import type { DiffRow, DiffStepSide, ErrorCluster, RunSummary, TrajectoryDiff } from '../types';
import { StatusDot } from './RunsExplorer';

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

  const deltaTone = (v: number) =>
    v > 0
      ? 'text-red-600 dark:text-red-400'
      : v < 0
        ? 'text-emerald-700 dark:text-emerald-400'
        : 'text-zinc-900 dark:text-zinc-100';

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
      {/* Top Inline Comparison Toolbar */}
      <section className="shrink-0 border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 py-2.5 dark:border-zinc-800">
        {runs.length < 2 ? (
          <div className="text-xs text-zinc-500">
            Ingest at least 2 trajectories to compare runs side by side.
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex min-w-0 flex-1 items-center gap-2">
              <label
                htmlFor="diff-run-a"
                className="shrink-0 font-mono text-[10.5px] font-semibold whitespace-nowrap text-zinc-500 uppercase"
              >
                Base A
              </label>
              <select
                id="diff-run-a"
                value={runA}
                onChange={(e) => setRunA(e.target.value)}
                className="h-7 min-w-0 flex-1 truncate rounded-md border border-zinc-200 bg-white px-2 text-xs text-zinc-900 focus:border-zinc-400 focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
              >
                <option value="" disabled>
                  Select baseline run...
                </option>
                {runA && !runIds.has(runA) && <option value={runA}>{runA}</option>}
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    [{r.status}] {r.name} ({r.run_id}) · {r.step_count} spans
                    {r.reward !== null ? ` · r=${r.reward.toFixed(2)}` : ''}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              disabled={!runA || !runB}
              onClick={() => {
                const a = runA;
                setRunA(runB);
                setRunB(a);
              }}
              title="Swap A / B"
              aria-label="Swap A and B"
              className="inline-flex h-7 shrink-0 items-center gap-1 rounded-md border border-zinc-200 bg-white px-2 text-xs text-zinc-600 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              <ArrowLeftRight className="h-3.5 w-3.5" />
            </button>

            <div className="flex min-w-0 flex-1 items-center gap-2">
              <label
                htmlFor="diff-run-b"
                className="shrink-0 font-mono text-[10.5px] font-semibold whitespace-nowrap text-zinc-500 uppercase"
              >
                Comp B
              </label>
              <select
                id="diff-run-b"
                value={runB}
                onChange={(e) => setRunB(e.target.value)}
                className="h-7 min-w-0 flex-1 truncate rounded-md border border-zinc-200 bg-white px-2 text-xs text-zinc-900 focus:border-zinc-400 focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
              >
                <option value="" disabled>
                  Select comparison run...
                </option>
                {runB && !runIds.has(runB) && <option value={runB}>{runB}</option>}
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    [{r.status}] {r.name} ({r.run_id}) · {r.step_count} spans
                    {r.reward !== null ? ` · r=${r.reward.toFixed(2)}` : ''}
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}
      </section>

      {diffError && (
        <div
          role="alert"
          className="border-b border-red-200 bg-red-50 px-4 py-2 text-xs text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300"
        >
          {diffError}
        </div>
      )}

      {/* Flat Divergence Telemetry Strip + Side-by-Side LCS Table */}
      {diffLoading ? (
        <div className="border-b border-zinc-200 px-4 py-8 text-center text-xs text-zinc-500 dark:border-zinc-800">
          Computing LCS trajectory alignment...
        </div>
      ) : diff ? (
        <section className="border-b border-zinc-200 dark:border-zinc-800">
          <div className="grid grid-cols-3 divide-x divide-y divide-zinc-200 border-b border-zinc-200 bg-[var(--surface-canvas)] lg:grid-cols-6 lg:divide-y-0 dark:divide-zinc-800 dark:border-zinc-800">
            <StatCell
              label="First Divergence"
              value={
                diff.first_divergence_row !== null
                  ? `Row #${diff.first_divergence_row}`
                  : 'Identical'
              }
              tone={
                diff.first_divergence_row !== null
                  ? 'text-amber-600 dark:text-amber-400'
                  : 'text-emerald-700 dark:text-emerald-400'
              }
            />
            <StatCell
              label="Equal Spans"
              value={String(diff.equal_steps)}
              tone="text-zinc-900 dark:text-zinc-100"
            />
            <StatCell
              label="Mod / + / −"
              value={`${diff.modified_steps} / +${diff.inserted_steps} / −${diff.deleted_steps}`}
              tone="text-zinc-900 dark:text-zinc-100"
            />
            <StatCell
              label="Token Δ (B−A)"
              value={`${diff.token_delta > 0 ? '+' : ''}${formatTokens(diff.token_delta)}`}
              tone={deltaTone(diff.token_delta)}
            />
            <StatCell
              label="Cost Δ (B−A)"
              value={`${diff.cost_delta_usd > 0 ? '+' : ''}${formatCost(diff.cost_delta_usd)}`}
              tone={deltaTone(diff.cost_delta_usd)}
            />
            <StatCell
              label="Latency Δ (B−A)"
              value={`${diff.duration_delta_ms > 0 ? '+' : ''}${formatDuration(diff.duration_delta_ms)}`}
              tone={deltaTone(diff.duration_delta_ms)}
            />
          </div>

          <div
            tabIndex={0}
            role="region"
            aria-label="LCS side-by-side step diff"
            className="overflow-x-auto"
          >
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 bg-[var(--surface-subtle)] text-[11px] font-medium text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                  <th scope="col" className="w-12 py-2 pr-2 pl-4 font-medium">
                    Row
                  </th>
                  <th scope="col" className="w-24 px-2 py-2 font-medium">
                    Op
                  </th>
                  <th scope="col" className="px-3 py-2 font-medium">
                    <button
                      type="button"
                      onClick={() => onOpenRun(diff.run_a.run_id)}
                      className="hover:text-zinc-900 hover:underline dark:hover:text-zinc-100"
                    >
                      A: {diff.run_a.name}
                    </button>
                  </th>
                  <th scope="col" className="px-3 py-2 font-medium">
                    <button
                      type="button"
                      onClick={() => onOpenRun(diff.run_b.run_id)}
                      className="hover:text-zinc-900 hover:underline dark:hover:text-zinc-100"
                    >
                      B: {diff.run_b.name}
                    </button>
                  </th>
                  <th scope="col" className="w-56 py-2 pr-4 pl-3 font-medium">
                    Diagnostic
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/70">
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
        </section>
      ) : null}

      {/* Cohort Failure Clustering (TOP ERRORS) */}
      <section className="flex-1">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 py-2 dark:border-zinc-800">
          <div className="flex items-center gap-2">
            <h2 className="text-[12px] font-semibold text-zinc-900 dark:text-zinc-100">
              Cohort Failure Clusters (TOP ERRORS)
            </h2>
            <span className="font-mono-num text-[11px] text-zinc-500">
              {clusters.length} signatures
            </span>
          </div>
          <select
            aria-label="Filter error clusters by dataset"
            value={datasetFilter}
            onChange={(e) => setDatasetFilter(e.target.value)}
            className="h-7 rounded-md border border-zinc-200 bg-white px-2 text-xs text-zinc-900 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100"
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
          <div className="p-6 text-center text-xs text-zinc-500">Clustering failures...</div>
        ) : clusters.length === 0 ? (
          <div className="flex items-center justify-center gap-2 p-8 text-xs text-emerald-700 dark:text-emerald-400">
            <CheckCircle2 className="h-3.5 w-3.5" /> Zero failing tool clusters detected.
          </div>
        ) : (
          <div
            tabIndex={0}
            role="region"
            aria-label="Top error clusters table"
            className="overflow-x-auto"
          >
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 bg-[var(--surface-canvas)] text-[11px] font-medium text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                  <th scope="col" className="py-2 pr-3 pl-4 font-medium">
                    Tool
                  </th>
                  <th scope="col" className="px-3 py-2 font-medium">
                    Normalized Error Signature
                  </th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">
                    Hits
                  </th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">
                    Fail / Pass
                  </th>
                  <th scope="col" className="w-32 px-3 py-2 font-medium">
                    Fail Share
                  </th>
                  <th scope="col" className="py-2 pr-4 pl-3 font-medium">
                    Sample Runs
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/70">
                {clusters.map((c, idx) => {
                  const pct = Math.round(c.failing_run_rate * 100);
                  return (
                    <tr
                      key={`${c.tool_name}-${idx}`}
                      className="hover:bg-zinc-50 dark:hover:bg-zinc-900/50"
                    >
                      <td className="py-2 pr-3 pl-4">
                        <span className="inline-flex items-center gap-1 font-mono text-[11px] font-medium text-zinc-800 dark:text-zinc-200">
                          <Wrench className="h-3 w-3 text-zinc-400" />
                          {c.tool_name}
                        </span>
                      </td>
                      <td className="max-w-md px-3 py-2 font-mono text-[11px] text-red-700 dark:text-red-400">
                        <div className="truncate" title={c.error_signature}>
                          {c.error_signature}
                        </div>
                      </td>
                      <td className="font-mono-num px-3 py-2 text-right text-zinc-700 dark:text-zinc-300">
                        {c.occurrence_count}
                      </td>
                      <td className="font-mono-num px-3 py-2 text-right">
                        <span className="font-medium text-red-600 dark:text-red-400">
                          {c.failing_run_count}
                        </span>
                        <span className="text-zinc-400"> / </span>
                        <span className="text-emerald-700 dark:text-emerald-400">
                          {c.passing_run_count}
                        </span>
                      </td>
                      <td className="px-3 py-2">
                        <div className="flex items-center gap-2">
                          <div className="h-1 flex-1 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                            <div
                              className="h-full rounded-full bg-red-500"
                              style={{ width: `${Math.min(100, pct)}%` }}
                            />
                          </div>
                          <span className="font-mono-num w-8 text-right text-[10.5px] text-zinc-500">
                            {pct}%
                          </span>
                        </div>
                      </td>
                      <td className="py-2 pr-4 pl-3">
                        <div className="flex flex-wrap gap-1">
                          {c.sample_run_ids.map((rid) => (
                            <button
                              key={rid}
                              type="button"
                              onClick={() => onOpenRun(rid)}
                              className="rounded border border-zinc-200 px-1.5 py-0.5 font-mono text-[10.5px] text-teal-700 hover:bg-zinc-100 focus-visible:ring-2 focus-visible:ring-teal-500 focus-visible:outline-none dark:border-zinc-700 dark:text-teal-400 dark:hover:bg-zinc-800"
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

function StatCell({ label, value, tone }: { label: string; value: string; tone: string }) {
  return (
    <div className="px-4 py-2">
      <div className="text-[10.5px] text-zinc-500 dark:text-zinc-400">{label}</div>
      <div className={`font-mono-num text-[13.5px] font-semibold ${tone}`}>{value}</div>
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
      ? 'bg-amber-50/40 dark:bg-amber-950/15'
      : row.op === 'INSERT'
        ? 'bg-emerald-50/40 dark:bg-emerald-950/15'
        : row.op === 'DELETE'
          ? 'bg-red-50/40 dark:bg-red-950/15'
          : '';
  const opCls =
    row.op === 'EQUAL'
      ? 'text-zinc-500'
      : row.op === 'MODIFIED'
        ? 'text-amber-700 dark:text-amber-400 font-semibold'
        : row.op === 'INSERT'
          ? 'text-emerald-700 dark:text-emerald-400 font-semibold'
          : 'text-red-600 dark:text-red-400 font-semibold';

  return (
    <tr className={`${rowBg} ${isFirstDiv ? 'border-l-2 border-l-amber-500' : ''}`}>
      <td className="font-mono-num py-2 pr-2 pl-4 align-top text-zinc-500">#{idx}</td>
      <td className="px-2 py-2 align-top">
        <div className={`font-mono text-[10.5px] ${opCls}`}>{row.op}</div>
        {isFirstDiv && (
          <div className="mt-0.5 font-mono text-[9.5px] text-amber-600 dark:text-amber-400">
            1st diverge
          </div>
        )}
      </td>
      <td className="px-3 py-2 align-top">
        <StepCell side={row.left} />
      </td>
      <td className="px-3 py-2 align-top">
        <StepCell side={row.right} />
      </td>
      <td className="py-2 pr-4 pl-3 align-top text-[11px] text-zinc-500 dark:text-zinc-400">
        {row.detail}
      </td>
    </tr>
  );
}

function StepCell({ side }: { side: DiffStepSide | null }) {
  if (!side) {
    return <span className="font-mono text-[11px] text-zinc-400 italic">—</span>;
  }
  return (
    <div className="space-y-0.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <StatusDot status={side.status} />
        <span className="font-mono text-[10.5px] text-zinc-500">#{side.step_index}</span>
        <span className="font-mono text-[10.5px] text-zinc-500">{side.kind}</span>
        <span className="font-medium text-zinc-900 dark:text-zinc-100">
          {side.tool_name ?? side.name}
        </span>
      </div>
      {side.input_preview && (
        <div
          title={side.input_preview}
          className="max-w-md truncate font-mono text-[11px] text-zinc-500"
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
                className="max-w-xs truncate rounded border border-zinc-200 px-1.5 py-0.2 font-mono text-[10px] text-teal-700 dark:border-zinc-700 dark:text-teal-400"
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
          className="max-w-md truncate font-mono text-[11px] text-zinc-700 dark:text-zinc-300"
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
      <div className="font-mono-num text-[10px] text-zinc-500">
        {formatTokens(side.input_tokens)}→{formatTokens(side.output_tokens)} ·{' '}
        {formatDuration(side.duration_ms)}
      </div>
    </div>
  );
}
