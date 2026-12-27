import { useEffect, useState } from 'react';
import { CheckCircle2, ShieldCheck } from 'lucide-react';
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

  const causeEntries = ca ? Object.entries(ca.busts_by_cause).sort((a, b) => b[1] - a[1]) : [];
  const maxCauseCount = causeEntries.reduce((acc, [, v]) => Math.max(acc, v), 1);

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
      {/* Row 1: Flat 2-Column Split Divided by 1px Hairline */}
      <div className="grid grid-cols-1 divide-y divide-zinc-200 border-b border-zinc-200 lg:grid-cols-2 lg:divide-x lg:divide-y-0 dark:divide-zinc-800 dark:border-zinc-800">
        {/* Merkle Storage Panel */}
        <section className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-[12.5px] font-semibold text-zinc-900 dark:text-zinc-100">
              Merkle-DAG Prefix Deduplication
            </h2>
            {st && (
              <span className="font-mono-num text-xs font-semibold text-teal-700 dark:text-teal-400">
                {st.total_compression_ratio.toFixed(1)}× total
              </span>
            )}
          </div>

          <div className="space-y-3 text-xs">
            <StorageBar
              label="Raw Trajectory Messages (Naive JSONL)"
              bytes={rawBytes}
              pct={rawPct}
              barClass="bg-zinc-400 dark:bg-zinc-600"
            />
            <StorageBar
              label={`BLAKE3 Merkle Prefix Dedup (${st?.dedup_ratio.toFixed(1) ?? '1.0'}×)`}
              bytes={dedupBytes}
              pct={dedupPct}
              barClass="bg-zinc-800 dark:bg-zinc-300"
            />
            <StorageBar
              label={`Zstd Block Compression (${st?.total_compression_ratio.toFixed(1) ?? '1.0'}×)`}
              bytes={zstdBytes}
              pct={zstdPct}
              barClass="bg-teal-600 dark:bg-teal-400"
            />
          </div>

          {st && (
            <div className="font-mono-num mt-4 flex flex-wrap gap-6 border-t border-zinc-100 pt-3 text-[11px] text-zinc-500 dark:border-zinc-800/80 dark:text-zinc-400">
              <span>
                blocks:{' '}
                <strong className="text-zinc-900 dark:text-zinc-100">
                  {st.unique_prefix_blocks.toLocaleString()}
                </strong>
              </span>
              <span>
                refs:{' '}
                <strong className="text-zinc-900 dark:text-zinc-100">
                  {st.total_block_references.toLocaleString()}
                </strong>
              </span>
              <span>
                reuse:{' '}
                <strong className="text-teal-700 dark:text-teal-400">
                  {st.unique_prefix_blocks > 0
                    ? (st.total_block_references / st.unique_prefix_blocks).toFixed(1)
                    : '1.0'}
                  ×
                </strong>
              </span>
            </div>
          )}
        </section>

        {/* Cache Bust Causes Panel */}
        <section className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-[12.5px] font-semibold text-zinc-900 dark:text-zinc-100">
              KV Cache Busts by Root Cause
            </h2>
            {ca && (
              <span className="font-mono-num text-xs font-semibold text-amber-600 dark:text-amber-400">
                {formatCost(ca.total_wasted_cost_usd)} wasted
              </span>
            )}
          </div>

          {ca && (
            <div className="font-mono-num mb-3 flex flex-wrap gap-5 border-b border-zinc-100 pb-2.5 text-[11px] text-zinc-500 dark:border-zinc-800/80 dark:text-zinc-400">
              <span>
                hit rate:{' '}
                <strong className="text-teal-700 dark:text-teal-400">
                  {(ca.overall_cache_hit_rate * 100).toFixed(1)}%
                </strong>
              </span>
              <span>
                busted runs:{' '}
                <strong className="text-zinc-900 dark:text-zinc-100">
                  {ca.runs_with_busts}/{ca.analyzed_runs}
                </strong>
              </span>
              <span>
                wasted:{' '}
                <strong className="text-zinc-900 dark:text-zinc-100">
                  {formatTokens(ca.total_wasted_tokens)} tok
                </strong>
              </span>
            </div>
          )}

          {causeEntries.length === 0 ? (
            <div className="flex items-center justify-center gap-2 py-6 text-xs text-emerald-700 dark:text-emerald-400">
              <CheckCircle2 className="h-3.5 w-3.5" /> No KV prompt cache busts detected.
            </div>
          ) : (
            <div className="space-y-2.5 text-xs">
              {causeEntries.map(([cause, count]) => (
                <div key={cause}>
                  <div className="mb-1 flex items-center justify-between">
                    <code className="font-mono text-[11px] text-zinc-700 dark:text-zinc-300">
                      {cause}
                    </code>
                    <span className="font-mono-num text-[11px] text-zinc-500 dark:text-zinc-400">
                      {count}
                    </span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                    <div
                      className="h-full rounded-full bg-amber-500"
                      style={{ width: `${Math.max(6, Math.round((count / maxCauseCount) * 100))}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Row 2: Top Busted Trajectories */}
      <section className="border-b border-zinc-200 dark:border-zinc-800">
        <div className="flex items-center justify-between border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 py-2 dark:border-zinc-800">
          <h2 className="text-[12px] font-semibold text-zinc-900 dark:text-zinc-100">
            Top Cache-Busted Trajectories
          </h2>
          <span className="text-[11px] text-zinc-500">Click row to open Cache Forensics</span>
        </div>
        {!ca || ca.top_busted_runs.length === 0 ? (
          <div className="p-6 text-center text-xs text-zinc-500">
            No cache-busted trajectories found.
          </div>
        ) : (
          <div tabIndex={0} role="region" aria-label="Top cache busted runs" className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 bg-[var(--surface-canvas)] text-[11px] font-medium text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                  <th scope="col" className="py-2 pr-3 pl-4 font-medium">
                    Run
                  </th>
                  <th scope="col" className="px-3 py-2 font-medium">
                    Model
                  </th>
                  <th scope="col" className="px-3 py-2 font-medium">
                    Primary Cause
                  </th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">
                    Busts
                  </th>
                  <th scope="col" className="px-3 py-2 text-right font-medium">
                    Wasted Tokens
                  </th>
                  <th scope="col" className="py-2 pr-4 pl-3 text-right font-medium">
                    Wasted Cost
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/70">
                {ca.top_busted_runs.map((r) => (
                  <tr
                    key={r.run_id}
                    onClick={() => onOpenRun(r.run_id, 'cache')}
                    className="cursor-pointer transition-colors hover:bg-zinc-50 dark:hover:bg-zinc-900/50"
                  >
                    <td className="py-2 pr-3 pl-4">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenRun(r.run_id, 'cache');
                        }}
                        className="rounded text-left font-medium text-zinc-900 hover:underline focus-visible:ring-2 focus-visible:ring-teal-500 focus-visible:outline-none dark:text-zinc-100"
                      >
                        {r.run_name}
                      </button>
                      <div className="font-mono text-[10.5px] text-zinc-500">{r.run_id}</div>
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-zinc-600 dark:text-zinc-300">
                      {r.model ?? '—'}
                    </td>
                    <td className="px-3 py-2">
                      <code className="rounded border border-amber-500/30 px-1.5 py-0.5 font-mono text-[10.5px] text-amber-700 dark:text-amber-300">
                        {r.primary_cause}
                      </code>
                    </td>
                    <td className="font-mono-num px-3 py-2 text-right font-medium text-amber-600 dark:text-amber-400">
                      {r.bust_count}
                    </td>
                    <td className="font-mono-num px-3 py-2 text-right text-zinc-700 dark:text-zinc-300">
                      {formatTokens(r.wasted_tokens)}
                    </td>
                    <td className="font-mono-num py-2 pr-4 pl-3 text-right font-medium text-red-600 dark:text-red-400">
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
      <section className="flex-1">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 py-2 dark:border-zinc-800">
          <div className="flex items-center gap-2">
            <h2 className="text-[12px] font-semibold text-zinc-900 dark:text-zinc-100">
              On-Ingest Secret &amp; PII Redaction Audit
            </h2>
            <span className="text-[11px] text-zinc-500">
              Metadata-only log · zero raw secrets stored
            </span>
          </div>
          {redactions && (
            <div className="font-mono-num flex items-center gap-3 text-[11px] text-zinc-500 dark:text-zinc-400">
              <span>
                <strong className="text-zinc-900 dark:text-zinc-100">
                  {redactions.total_matches}
                </strong>{' '}
                matches
              </span>
              <span>
                <strong className="text-zinc-900 dark:text-zinc-100">
                  {redactions.affected_runs}
                </strong>{' '}
                runs
              </span>
            </div>
          )}
        </div>

        {redactionError ? (
          <div role="alert" className="p-4 text-xs text-red-600 dark:text-red-400">
            {redactionError}
          </div>
        ) : loadingRedactions ? (
          <div className="p-6 text-center text-xs text-zinc-500">Loading redaction audit...</div>
        ) : !redactions || redactions.total_events === 0 ? (
          <div className="flex items-center justify-center gap-2 p-8 text-xs text-emerald-700 dark:text-emerald-400">
            <ShieldCheck className="h-3.5 w-3.5" /> Clean ingest — zero secret or PII leaks detected.
          </div>
        ) : (
          <div>
            <div className="flex flex-wrap gap-1.5 border-b border-zinc-100 px-4 py-2 dark:border-zinc-800/80">
              {Object.entries(redactions.by_rule).map(([rule, cnt]) => (
                <span
                  key={rule}
                  className="font-mono-num rounded border border-zinc-200 px-2 py-0.5 text-[11px] text-zinc-700 dark:border-zinc-700 dark:text-zinc-300"
                >
                  {rule}: <strong>{cnt}</strong>
                </span>
              ))}
            </div>

            <div tabIndex={0} role="region" aria-label="Recent redaction events" className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-zinc-200 text-[11px] font-medium text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                    <th scope="col" className="py-2 pr-3 pl-4 font-medium">
                      Rule
                    </th>
                    <th scope="col" className="px-3 py-2 font-medium">
                      Category
                    </th>
                    <th scope="col" className="px-3 py-2 font-medium">
                      Mode
                    </th>
                    <th scope="col" className="px-3 py-2 font-medium">
                      Run / Span
                    </th>
                    <th scope="col" className="px-3 py-2 text-right font-medium">
                      Matches
                    </th>
                    <th scope="col" className="py-2 pr-4 pl-3 text-right font-medium">
                      Timestamp
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/70">
                  {redactions.recent_events.map((ev) => (
                    <tr key={ev.event_id} className="hover:bg-zinc-50 dark:hover:bg-zinc-900/50">
                      <td className="py-2 pr-3 pl-4 font-mono font-medium text-zinc-900 dark:text-zinc-100">
                        {ev.rule_name}
                      </td>
                      <td className="px-3 py-2 font-mono text-[11px] text-zinc-500 uppercase">
                        {ev.category}
                      </td>
                      <td className="px-3 py-2">
                        <span
                          className={`font-mono text-[10.5px] font-medium uppercase ${
                            ev.mode === 'redact'
                              ? 'text-teal-700 dark:text-teal-400'
                              : 'text-amber-600 dark:text-amber-400'
                          }`}
                        >
                          {ev.mode}
                        </span>
                      </td>
                      <td className="px-3 py-2 font-mono text-[11px]">
                        <button
                          type="button"
                          onClick={() => onOpenRun(ev.run_id)}
                          className="rounded text-teal-700 hover:underline focus-visible:ring-2 focus-visible:ring-teal-500 focus-visible:outline-none dark:text-teal-400"
                        >
                          {ev.run_id}
                        </button>
                        {ev.span_id && (
                          <span className="ml-1.5 text-[10.5px] text-zinc-500">
                            {ev.span_id.slice(0, 14)}
                          </span>
                        )}
                      </td>
                      <td className="font-mono-num px-3 py-2 text-right font-medium">
                        {ev.match_count}
                      </td>
                      <td className="font-mono-num py-2 pr-4 pl-3 text-right text-[11px] text-zinc-500">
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
      <div className="mb-1 flex items-center justify-between text-[11.5px]">
        <span className="text-zinc-600 dark:text-zinc-400">{label}</span>
        <span className="font-mono-num font-medium text-zinc-900 dark:text-zinc-100">
          {formatBytes(bytes)}
        </span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
        <div
          className={`h-full rounded-full transition-all ${barClass}`}
          style={{ width: `${widthPct}%` }}
        />
      </div>
    </div>
  );
}
