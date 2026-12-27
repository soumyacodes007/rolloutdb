import { useRef, useState } from 'react';
import { Download, Play, ShieldCheck, Terminal } from 'lucide-react';
import { executeQuery } from '../api';
import type { QueryResult } from '../types';

const PRESETS = [
  {
    label: 'Top Costly Runs (SQL)',
    query:
      'SELECT run_id, name, model, status, reward, total_input_tokens, total_cached_tokens, ROUND(total_cost_usd, 4) AS cost_usd\nFROM runs\nORDER BY total_cost_usd DESC\nLIMIT 20;',
  },
  {
    label: 'Retry Loops (WHERE TRAJECTORY)',
    query:
      "SELECT run_id, name, model, status, error_count, ROUND(total_cost_usd, 4) AS cost_usd\nFROM runs\nWHERE TRAJECTORY 'TOOL(bash, ERROR) >> TOOL(bash, ERROR) >> TOOL(bash, ERROR)';",
  },
  {
    label: 'Cache Bust Forensics',
    query: "ANALYZE CACHE 'run_django_fail_02';",
  },
  {
    label: 'Diff Pass vs Fail',
    query: "DIFF TRAJECTORIES 'run_django_pass_01' VS 'run_django_fail_02';",
  },
  {
    label: 'Top Error Clusters',
    query: "TOP ERRORS DATASET 'swe-bench-lite' LIMIT 15;",
  },
  {
    label: 'Mine DPO Pairs',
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
    // Neutralize spreadsheet formula injection while preserving real numeric values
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
    <div className="space-y-4">
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Terminal className="h-4 w-4 text-blue-600" />
            <h1 className="text-sm font-semibold text-slate-900 dark:text-white">
              ATQL &amp; Read-Only SQL Console
            </h1>
          </div>
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300">
            <ShieldCheck className="h-3 w-3" /> Read-only SQLite sandbox + 5s timeout
          </span>
        </div>

        {/* One-Click Example Templates */}
        <div className="mb-3 flex flex-wrap gap-1.5">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => {
                setQuery(p.query);
                void run(p.query);
              }}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:border-blue-400 hover:text-blue-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              {p.label}
            </button>
          ))}
        </div>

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
          className="w-full rounded-lg border border-slate-200 bg-slate-950 p-3.5 font-mono text-xs leading-relaxed text-slate-100 focus:border-blue-500 focus:outline-none dark:border-slate-700"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-slate-500">
            Tip: Press{' '}
            <kbd className="rounded border px-1 py-0.5 font-mono text-[10px]">Ctrl+Enter</kbd> to
            execute
          </span>
          <div className="flex items-center gap-2">
            {result && (
              <>
                <button
                  type="button"
                  onClick={exportCsv}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> CSV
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
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> JSON
                </button>
              </>
            )}
            <button
              type="button"
              disabled={running}
              onClick={() => void run()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-1.5 text-xs font-medium text-white shadow-xs hover:bg-blue-700 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {running ? 'Running...' : 'Run Query'}
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-red-50 p-4 font-mono text-xs text-red-800 dark:border-red-900 dark:bg-red-950/40 dark:text-red-200"
        >
          {error}
        </div>
      )}

      {result && (
        <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/80 px-4 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-800/40">
            <span className="font-medium text-slate-700 dark:text-slate-200">
              {result.summary}
            </span>
            <div className="font-mono-num flex items-center gap-2 text-[11px] text-slate-500">
              <span className="rounded bg-blue-50 px-2 py-0.5 font-semibold text-blue-700 dark:bg-blue-950 dark:text-blue-300">
                {result.kind}
              </span>
              {result.truncated && (
                <span className="rounded bg-amber-100 px-2 py-0.5 font-semibold text-amber-800 dark:bg-amber-900/70 dark:text-amber-200">
                  Truncated at {result.row_count} rows
                </span>
              )}
              <span>{result.row_count} rows</span>
              <span>• {result.elapsed_ms.toFixed(2)} ms</span>
            </div>
          </div>

          <div
            tabIndex={0}
            role="region"
            aria-label="Query results table"
            className="overflow-x-auto"
          >
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/50 text-[11px] font-semibold text-slate-500 uppercase dark:border-slate-800 dark:bg-slate-800/30 dark:text-slate-400">
                  {result.columns.map((col, ci) => (
                    <th key={`${col}-${ci}`} scope="col" className="px-3.5 py-2 font-mono">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {result.rows.map((row, ri) => (
                  <tr key={ri} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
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
                          className="font-mono-num max-w-md truncate px-3.5 py-2 text-slate-700 dark:text-slate-200"
                        >
                          {isRunCol ? (
                            <button
                              type="button"
                              onClick={() => onOpenRun(cell)}
                              className="text-blue-600 underline decoration-blue-300 hover:text-blue-800 dark:text-blue-400"
                            >
                              {cell}
                            </button>
                          ) : cell === null || cell === undefined ? (
                            <span className="text-slate-400">null</span>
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
      )}
    </div>
  );
}
