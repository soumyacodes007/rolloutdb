import { useRef, useState } from 'react';
import { Download, Play, ShieldCheck } from 'lucide-react';
import { executeQuery } from '../api';
import type { QueryResult } from '../types';

const PRESETS = [
  {
    label: 'Top Costly Runs',
    query:
      'SELECT run_id, name, model, status, reward, total_input_tokens, total_cached_tokens, ROUND(total_cost_usd, 4) AS cost_usd\nFROM runs\nORDER BY total_cost_usd DESC\nLIMIT 20;',
  },
  {
    label: 'WHERE TRAJECTORY',
    query:
      "SELECT run_id, name, model, status, error_count, ROUND(total_cost_usd, 4) AS cost_usd\nFROM runs\nWHERE TRAJECTORY 'TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)';",
  },
  {
    label: 'ANALYZE CACHE',
    query: "ANALYZE CACHE 'run_django_fail_02';",
  },
  {
    label: 'DIFF Runs',
    query: "DIFF TRAJECTORIES 'run_django_pass_01' VS 'run_django_fail_02';",
  },
  {
    label: 'TOP ERRORS',
    query: "TOP ERRORS DATASET 'swe-bench-lite' LIMIT 15;",
  },
  {
    label: 'MINE DPO PAIRS',
    query: "MINE DPO PAIRS DATASET 'swe-bench-lite' MIN_MARGIN 0.5;",
  },
  {
    label: 'Hybrid RRF Search',
    query: "HYBRID SEARCH 'network connection timeout retry' LIMIT 10;",
  },
];

export function AtqlConsole({ onOpenRun }: { onOpenRun: (runId: string) => void }) {
  const [query, setQuery] = useState(PRESETS[0].query);
  const [result, setResult] = useState<QueryResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const reqSeqRef = useRef(0);

  const run = async (q = query) => {
    const reqId = ++reqSeqRef.current;
    setRunning(true);
    setError(null);
    try {
      const res = await executeQuery(q);
      if (reqId !== reqSeqRef.current) return;
      setResult(res);
    } catch (e) {
      if (reqId !== reqSeqRef.current) return;
      setError(e instanceof Error ? e.message : String(e));
      setResult(null);
    } finally {
      if (reqId === reqSeqRef.current) setRunning(false);
    }
  };

  const downloadFile = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const exportCsv = () => {
    if (!result) return;
    const esc = (v: unknown) => {
      if (v === null || v === undefined) return '""';
      if (typeof v === 'number' && Number.isFinite(v)) return String(v);
      let s = typeof v === 'string' ? v : JSON.stringify(v);
      if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(s)) {
        s = `'${s}`;
      }
      return `"${s.replace(/"/g, '""')}"`;
    };
    const lines = [
      result.columns.map(esc).join(','),
      ...result.rows.map((r) => r.map(esc).join(',')),
    ];
    downloadFile(lines.join('\n'), 'rolloutdb_query.csv', 'text/csv;charset=utf-8');
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Top Preset Bar & Sandbox Notice */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 py-2 dark:border-zinc-800">
        <div className="flex flex-wrap items-center gap-1">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => {
                setQuery(p.query);
                void run(p.query);
              }}
              className="h-6 rounded border border-zinc-200 bg-white px-2 font-mono text-[11px] text-zinc-700 transition-colors hover:border-zinc-400 hover:text-zinc-950 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300 dark:hover:border-zinc-600 dark:hover:text-zinc-100"
            >
              {p.label}
            </button>
          ))}
        </div>
        <span className="inline-flex items-center gap-1 text-[11px] text-zinc-500 dark:text-zinc-400">
          <ShieldCheck className="h-3.5 w-3.5 text-teal-600 dark:text-teal-400" />
          Read-only SQLite sandbox · 5s timeout
        </span>
      </div>

      {/* Edge-to-Edge Code Editor */}
      <section className="shrink-0 border-b border-zinc-200 dark:border-zinc-800">
        <textarea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
              e.preventDefault();
              void run();
            }
          }}
          rows={5}
          spellCheck={false}
          aria-label="ATQL or SQL query editor"
          className="font-mono-num block w-full resize-y bg-zinc-50 px-4 py-3 text-[12.5px] leading-relaxed text-zinc-900 focus:outline-none dark:bg-[#0d0d10] dark:text-zinc-100"
        />
        <div className="flex h-9 items-center justify-between border-t border-zinc-200 bg-[var(--surface-canvas)] px-4 dark:border-zinc-800">
          <span className="text-[11px] text-zinc-500">
            Press{' '}
            <kbd className="rounded border border-zinc-200 px-1 py-0.5 font-mono text-[10px] dark:border-zinc-700">
              Ctrl+Enter
            </kbd>{' '}
            to execute
          </span>
          <div className="flex items-center gap-1.5">
            {result && (
              <>
                <button
                  type="button"
                  onClick={exportCsv}
                  className="inline-flex h-6 items-center gap-1 rounded border border-zinc-200 px-2 text-[11px] text-zinc-600 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                >
                  <Download className="h-3 w-3" /> CSV
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadFile(
                      JSON.stringify(result, null, 2),
                      'rolloutdb_query.json',
                      'application/json'
                    )
                  }
                  className="inline-flex h-6 items-center gap-1 rounded border border-zinc-200 px-2 text-[11px] text-zinc-600 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
                >
                  <Download className="h-3 w-3" /> JSON
                </button>
              </>
            )}
            <button
              type="button"
              disabled={running}
              onClick={() => void run()}
              className="inline-flex h-6 items-center gap-1 rounded bg-zinc-900 px-3 text-[11.5px] font-medium text-white hover:bg-zinc-800 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
            >
              <Play className="h-3 w-3" />
              {running ? 'Running...' : 'Run'}
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="shrink-0 border-b border-red-200 bg-red-50 px-4 py-2.5 font-mono text-xs text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300"
        >
          {error}
        </div>
      )}

      {/* Full-Bleed Results Grid */}
      {result ? (
        <section className="flex min-h-0 flex-1 flex-col overflow-hidden">
          <div className="flex h-8 shrink-0 items-center justify-between border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 text-[11px] dark:border-zinc-800">
            <span className="font-medium text-zinc-700 dark:text-zinc-300">{result.summary}</span>
            <div className="font-mono-num flex items-center gap-3 text-zinc-500">
              <span className="font-medium text-teal-700 dark:text-teal-400">{result.kind}</span>
              {result.truncated && (
                <span className="text-amber-600 dark:text-amber-400">
                  truncated @ {result.row_count}
                </span>
              )}
              <span>{result.row_count} rows</span>
              <span>{result.elapsed_ms.toFixed(2)} ms</span>
            </div>
          </div>

          <div
            tabIndex={0}
            role="region"
            aria-label="Query results table"
            className="min-h-0 flex-1 overflow-auto"
          >
            <table className="w-full border-collapse text-left text-xs">
              <thead className="sticky top-0 border-b border-zinc-200 bg-[var(--surface-subtle)] text-[11px] font-medium text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                <tr>
                  {result.columns.map((col, ci) => (
                    <th key={`${col}-${ci}`} scope="col" className="px-3.5 py-2 font-mono font-medium">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/70">
                {result.rows.map((row, ri) => (
                  <tr key={ri} className="hover:bg-zinc-50 dark:hover:bg-zinc-900/50">
                    {row.map((cell, ci) => {
                      const colName = result.columns[ci];
                      const isRunCol =
                        (colName === 'run_id' ||
                          colName === 'chosen_run_id' ||
                          colName === 'rejected_run_id' ||
                          colName === 'child_run_id') &&
                        typeof cell === 'string' &&
                        cell.length > 0;
                      return (
                        <td
                          key={ci}
                          className="font-mono-num max-w-md truncate px-3.5 py-1.5 text-zinc-800 dark:text-zinc-200"
                        >
                          {isRunCol ? (
                            <button
                              type="button"
                              onClick={() => onOpenRun(cell)}
                              className="text-teal-700 hover:underline dark:text-teal-400"
                            >
                              {cell}
                            </button>
                          ) : cell === null || cell === undefined ? (
                            <span className="text-zinc-400">null</span>
                          ) : typeof cell === 'object' ? (
                            JSON.stringify(cell)
                          ) : (
                            String(cell)
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : (
        <div className="flex flex-1 items-center justify-center text-xs text-zinc-500">
          Pick a preset or run any read-only SQL / ATQL query above.
        </div>
      )}
    </div>
  );
}
