import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Database,
  Flame,
  HardDrive,
  Lock,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { fetchRedactions, formatBytes, formatCost, formatTokens } from '../api';
import type { RedactionAuditSummary, StatsResponse } from '../types';

interface AnalyticsViewProps {
  stats: StatsResponse | null;
  refreshTick: number;
  onOpenRun: (runId: string, initialTab?: 'messages' | 'cache') => void;
}

export function AnalyticsView({ stats, refreshTick, onOpenRun }: AnalyticsViewProps) {
  const [redactions, setRedactions] = useState<RedactionAuditSummary | null>(null);
  const [loadingRedactions, setLoadingRedactions] = useState(true);
  const [redactionError, setRedactionError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoadingRedactions(true);
    fetchRedactions(undefined, 100)
      .then((res) => {
        if (active) {
          setRedactions(res);
          setRedactionError(null);
        }
      })
      .catch((e) => {
        if (active) setRedactionError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (active) setLoadingRedactions(false);
      });
    return () => {
      active = false;
    };
  }, [refreshTick]);

  const st = stats?.storage;
  const ca = stats?.cache;

  const rawBytes = st?.raw_message_bytes ?? 0;
  const dedupBytes = st?.dedup_uncompressed_bytes ?? 0;
  const zstdBytes = st?.compressed_block_bytes ?? 0;
  const rawPct = rawBytes > 0 ? 100 : 0;
  const dedupPct = rawBytes > 0 ? Math.max(2, Math.round((dedupBytes / rawBytes) * 100)) : 0;
  const zstdPct = rawBytes > 0 ? Math.max(2, Math.round((zstdBytes / rawBytes) * 100)) : 0;

  const causeEntries = ca
    ? Object.entries(ca.busts_by_cause).sort((a, b) => b[1] - a[1])
    : [];
  const maxCauseCount = causeEntries.reduce((acc, [, v]) => Math.max(acc, v), 1);

  return (
    <div className="space-y-5">
      <header>
        <h1 className="flex items-center gap-2 text-base font-semibold text-slate-900 dark:text-white">
          <Flame className="h-4 w-4 text-amber-500" />
          KV Prompt Cache Health, Merkle Storage &amp; Redaction Audit
        </h1>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Fleet-wide KV prefix cache-bust forensics, BLAKE3 Merkle-DAG compression efficiency, and
          zero-leak secret/PII redaction audit logs.
        </p>
      </header>

      {/* Row 1: Merkle-DAG Storage Breakdown + Cache Bust Causes */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Merkle Storage Panel */}
        <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-white">
              <HardDrive className="h-4 w-4 text-blue-600 dark:text-blue-400" />
              Merkle-DAG Prefix Deduplication
            </h2>
            {st && (
              <span className="font-mono-num rounded-full bg-blue-50 px-2.5 py-0.5 text-xs font-semibold text-blue-700 dark:bg-blue-950/60 dark:text-blue-300">
                {st.total_compression_ratio.toFixed(1)}× total savings
              </span>
            )}
          </div>

          <div className="space-y-3 text-xs">
            <StorageBar
              label="Raw Trajectory Messages (Naive JSONL)"
              bytes={rawBytes}
              pct={rawPct}
              barClass="bg-slate-400 dark:bg-slate-600"
            />
            <StorageBar
              label={`After BLAKE3 Merkle Prefix Dedup (${st?.dedup_ratio.toFixed(1) ?? '1.0'}×)`}
              bytes={dedupBytes}
              pct={dedupPct}
              barClass="bg-blue-500"
            />
            <StorageBar
              label={`After Zstd Block Compression (${st?.total_compression_ratio.toFixed(1) ?? '1.0'}×)`}
              bytes={zstdBytes}
              pct={zstdPct}
              barClass="bg-emerald-500"
            />
          </div>

          {st && (
            <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-100 pt-3 text-xs dark:border-slate-800">
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Unique Blocks</div>
                <div className="font-mono-num font-semibold text-slate-800 dark:text-slate-100">
                  {st.unique_prefix_blocks.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">
                  Total References
                </div>
                <div className="font-mono-num font-semibold text-slate-800 dark:text-slate-100">
                  {st.total_block_references.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Reuse Factor</div>
                <div className="font-mono-num font-semibold text-blue-600 dark:text-blue-400">
                  {st.unique_prefix_blocks > 0
                    ? (st.total_block_references / st.unique_prefix_blocks).toFixed(1)
                    : '1.0'}
                  ×
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Cache Bust Causes Panel */}
        <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-white">
              <Flame className="h-4 w-4 text-amber-500" />
              KV Cache Busts by Root Cause
            </h2>
            {ca && (
              <span className="font-mono-num rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-700 dark:bg-amber-950/60 dark:text-amber-300">
                {formatCost(ca.total_wasted_cost_usd)} wasted
              </span>
            )}
          </div>

          {ca && (
            <div className="mb-3 grid grid-cols-3 gap-2 rounded-lg bg-slate-50 p-2.5 text-xs dark:bg-slate-800/60">
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Cache Hit Rate</div>
                <div className="font-mono-num font-semibold text-emerald-600 dark:text-emerald-400">
                  {(ca.overall_cache_hit_rate * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Busted Runs</div>
                <div className="font-mono-num font-semibold text-amber-600 dark:text-amber-400">
                  {ca.runs_with_busts} / {ca.analyzed_runs}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Wasted Tokens</div>
                <div className="font-mono-num font-semibold text-slate-800 dark:text-slate-100">
                  {formatTokens(ca.total_wasted_tokens)}
                </div>
              </div>
            </div>
          )}

          {causeEntries.length === 0 ? (
            <div className="flex items-center justify-center gap-2 py-6 text-xs text-emerald-600 dark:text-emerald-400">
              <CheckCircle2 className="h-4 w-4" /> No KV prompt cache busts detected across fleet.
            </div>
          ) : (
            <div className="space-y-2.5 text-xs">
              {causeEntries.map(([cause, count]) => (
                <div key={cause}>
                  <div className="mb-1 flex items-center justify-between">
                    <code className="font-mono text-[11px] font-medium text-slate-700 dark:text-slate-200">
                      {cause}
                    </code>
                    <span className="font-mono-num text-[11px] font-semibold text-amber-700 dark:text-amber-300">
                      {count} bust{count === 1 ? '' : 's'}
                    </span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div
                      className="h-full rounded-full bg-amber-500"
                      style={{ width: `${Math.max(8, Math.round((count / maxCauseCount) * 100))}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Row 2: Top Busted Runs */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center justify-between border-b border-slate-200 bg-slate-50/70 px-4 py-2.5 dark:border-slate-800 dark:bg-slate-800/40">
          <h2 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-white">
            <Database className="h-4 w-4 text-amber-500" />
            Top Cache-Busted Trajectories
          </h2>
          <span className="text-[11px] text-slate-500 dark:text-slate-400">
            Click any run to open Prompt Cache Forensics
          </span>
        </div>
        {!ca || ca.top_busted_runs.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-500 dark:text-slate-400">
            No cache-busted trajectories found.
          </div>
        ) : (
          <div tabIndex={0} role="region" aria-label="Top cache busted runs" className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/50 text-[11px] font-semibold text-slate-500 uppercase dark:border-slate-800 dark:bg-slate-800/30 dark:text-slate-400">
                  <th scope="col" className="px-4 py-2">
                    Run
                  </th>
                  <th scope="col" className="px-3 py-2">
                    Model
                  </th>
                  <th scope="col" className="px-3 py-2">
                    Primary Cause
                  </th>
                  <th scope="col" className="px-3 py-2 text-right">
                    Busts
                  </th>
                  <th scope="col" className="px-3 py-2 text-right">
                    Wasted Tokens
                  </th>
                  <th scope="col" className="px-4 py-2 text-right">
                    Wasted Cost
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {ca.top_busted_runs.map((r) => (
                  <tr
                    key={r.run_id}
                    onClick={() => onOpenRun(r.run_id, 'cache')}
                    className="cursor-pointer transition hover:bg-amber-50/50 dark:hover:bg-slate-800/60"
                  >
                    <td className="px-4 py-2.5">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenRun(r.run_id, 'cache');
                        }}
                        className="rounded text-left font-medium text-slate-900 hover:text-blue-600 hover:underline focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:outline-none dark:text-slate-100"
                      >
                        {r.run_name}
                      </button>
                      <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                        {r.run_id}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                      {r.model ?? '—'}
                    </td>
                    <td className="px-3 py-2.5">
                      <code className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-[11px] text-amber-800 dark:bg-amber-900/60 dark:text-amber-200">
                        {r.primary_cause}
                      </code>
                    </td>
                    <td className="font-mono-num px-3 py-2.5 text-right font-semibold text-amber-700 dark:text-amber-300">
                      {r.bust_count}
                    </td>
                    <td className="font-mono-num px-3 py-2.5 text-right text-slate-700 dark:text-slate-200">
                      {formatTokens(r.wasted_tokens)}
                    </td>
                    <td className="font-mono-num px-4 py-2.5 text-right font-semibold text-red-600 dark:text-red-400">
                      {formatCost(r.wasted_cost_usd)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Row 3: On-Ingest Secret & PII Redaction Audit */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-3 dark:border-slate-800 dark:bg-slate-800/40">
          <div>
            <h2 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-white">
              <Lock className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
              On-Ingest Secret &amp; PII Redaction Audit
            </h2>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Atomic metadata-only audit trail — zero raw secrets or PII are ever persisted in
              redaction logs.
            </p>
          </div>
          {redactions && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="font-mono-num rounded-md bg-slate-100 px-2 py-1 font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                {redactions.total_matches} matches
              </span>
              <span className="font-mono-num rounded-md bg-slate-100 px-2 py-1 font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                {redactions.affected_runs} affected runs
              </span>
            </div>
          )}
        </div>

        {redactionError ? (
          <div role="alert" className="p-4 text-xs text-red-600 dark:text-red-400">
            {redactionError}
          </div>
        ) : loadingRedactions ? (
          <div className="p-6 text-center text-xs text-slate-500 dark:text-slate-400">
            Loading redaction audit...
          </div>
        ) : !redactions || redactions.total_events === 0 ? (
          <div className="flex items-center justify-center gap-2 p-6 text-xs text-emerald-600 dark:text-emerald-400">
            <ShieldCheck className="h-4 w-4" /> Clean ingest — zero secret or PII leaks detected
            across stored trajectories.
          </div>
        ) : (
          <div className="space-y-3 p-4">
            {/* Breakdown chips */}
            <div className="flex flex-wrap gap-2">
              {Object.entries(redactions.by_rule).map(([rule, cnt]) => (
                <span
                  key={rule}
                  className="inline-flex items-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 font-mono text-[11px] font-medium text-rose-800 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-200"
                >
                  <ShieldAlert className="h-3 w-3" />
                  {rule}: <strong>{cnt}</strong>
                </span>
              ))}
            </div>

            <div tabIndex={0} role="region" aria-label="Recent redaction events" className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-[11px] font-semibold text-slate-500 uppercase dark:border-slate-800 dark:text-slate-400">
                    <th scope="col" className="py-2 pr-3">
                      Rule
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Category
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Mode
                    </th>
                    <th scope="col" className="px-3 py-2">
                      Run / Span
                    </th>
                    <th scope="col" className="px-3 py-2 text-right">
                      Matches
                    </th>
                    <th scope="col" className="py-2 pl-3 text-right">
                      Timestamp
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {redactions.recent_events.map((ev) => (
                    <tr key={ev.event_id}>
                      <td className="py-2 pr-3 font-mono font-semibold text-slate-800 dark:text-slate-100">
                        {ev.rule_name}
                      </td>
                      <td className="px-3 py-2">
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] uppercase dark:bg-slate-800">
                          {ev.category}
                        </span>
                      </td>
                      <td className="px-3 py-2">
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                            ev.mode === 'redact'
                              ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-200'
                              : 'bg-amber-100 text-amber-800 dark:bg-amber-900/60 dark:text-amber-200'
                          }`}
                        >
                          {ev.mode}
                        </span>
                      </td>
                      <td className="px-3 py-2 font-mono text-[11px]">
                        <button
                          type="button"
                          onClick={() => onOpenRun(ev.run_id)}
                          className="rounded text-blue-600 hover:underline focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:outline-none dark:text-blue-400"
                        >
                          {ev.run_id}
                        </button>
                        {ev.span_id && (
                          <span className="ml-1.5 text-[10px] text-slate-500 dark:text-slate-400">
                            ({ev.span_id.slice(0, 14)})
                          </span>
                        )}
                      </td>
                      <td className="font-mono-num px-3 py-2 text-right font-semibold">
                        {ev.match_count}
                      </td>
                      <td className="font-mono-num py-2 pl-3 text-right text-[11px] text-slate-500 dark:text-slate-400">
                        {ev.created_at.replace('T', ' ').slice(0, 19)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

function StorageBar({
  label,
  bytes,
  pct,
  barClass,
}: {
  label: string;
  bytes: number;
  pct: number;
  barClass: string;
}) {
  const widthPct = bytes === 0 ? 0 : Math.min(100, Math.max(2, pct));
  return (
    <div>
      <div className="mb-1 flex items-center justify-between">
        <span className="text-slate-600 dark:text-slate-300">{label}</span>
        <span className="font-mono-num font-semibold text-slate-800 dark:text-slate-100">
          {formatBytes(bytes)}
        </span>
      </div>
      <div className="h-2.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
        <div
          className={`h-full rounded-full transition-all ${barClass}`}
          style={{ width: `${widthPct}%` }}
        />
      </div>
    </div>
  );
}
