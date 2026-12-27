import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Binary,
  CheckCircle2,
  Download,
  FileJson,
  FileSpreadsheet,
  GitCompare,
  Sparkles,
} from 'lucide-react';
import { downloadExport, formatTokens, previewExport } from '../api';
import type {
  ExportFormat,
  ExportPreviewResponse,
  ExportRequestParams,
  RunSummary,
} from '../types';

interface ExportStudioProps {
  runs: RunSummary[];
  knownProjects: string[];
}

const FORMAT_CARDS: Array<{
  id: ExportFormat;
  title: string;
  ext: string;
  desc: string;
  icon: typeof FileJson;
}> = [
  {
    id: 'grpo_jsonl',
    title: 'GRPO / RLVR JSONL',
    ext: '.jsonl',
    desc: 'Group-normalized advantages, exact token_ids, logprobs & loss_mask',
    icon: FileJson,
  },
  {
    id: 'rlpack',
    title: 'Binary RLPack',
    ext: '.rlpack',
    desc: 'Zero-drift ZigZag/LEB128 + fp16 + bitmask binary tensor archive',
    icon: Binary,
  },
  {
    id: 'dpo_jsonl',
    title: 'DPO Preference Pairs',
    ext: '.jsonl',
    desc: 'Chosen vs rejected rollouts mined per task with reward margin',
    icon: GitCompare,
  },
  {
    id: 'parquet_runs',
    title: 'Apache Parquet (Runs)',
    ext: '.parquet',
    desc: 'Zstd-compressed Arrow columnar table ready for DuckDB / Polars',
    icon: FileSpreadsheet,
  },
  {
    id: 'parquet_steps',
    title: 'Apache Parquet (Steps)',
    ext: '.parquet',
    desc: 'Full step waterfall + prompts + tools + exact RL token tensors',
    icon: FileSpreadsheet,
  },
];

export function ExportStudio({ runs, knownProjects }: ExportStudioProps) {
  const [format, setFormat] = useState<ExportFormat>('grpo_jsonl');
  const [project, setProject] = useState('');
  const [dataset, setDataset] = useState('');
  const [minReward, setMinReward] = useState('');
  const [nonzeroVarianceOnly, setNonzeroVarianceOnly] = useState(true);
  const [requireTokenIds, setRequireTokenIds] = useState(false);
  const [minMargin, setMinMargin] = useState('0.2');

  const [preview, setPreview] = useState<ExportPreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const [downloading, setDownloading] = useState(false);
  const [downloadStatus, setDownloadStatus] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const previewReqRef = useRef(0);

  const datasets = useMemo(() => {
    const s = new Set<string>();
    for (const r of runs) if (r.dataset) s.add(r.dataset);
    return Array.from(s).sort();
  }, [runs]);

  const isDpo = format === 'dpo_jsonl';
  const isParquet = format === 'parquet_runs' || format === 'parquet_steps';
  const isGrpoLike = format === 'grpo_jsonl' || format === 'rlpack';

  const requestParams = useMemo((): ExportRequestParams => {
    const parsedMinReward =
      minReward.trim() !== '' && Number.isFinite(Number(minReward))
        ? Number(minReward)
        : undefined;
    const parsedMargin =
      minMargin.trim() !== '' && Number.isFinite(Number(minMargin))
        ? Math.max(0, Number(minMargin))
        : 0.2;
    return {
      format,
      project: !isDpo && project ? project : undefined,
      dataset: dataset || undefined,
      min_reward: !isDpo ? parsedMinReward : undefined,
      nonzero_variance_only: isGrpoLike ? nonzeroVarianceOnly : false,
      require_token_ids: isGrpoLike ? requireTokenIds : false,
      min_margin: isDpo ? parsedMargin : undefined,
    };
  }, [
    format,
    isDpo,
    isGrpoLike,
    project,
    dataset,
    minReward,
    nonzeroVarianceOnly,
    requireTokenIds,
    minMargin,
  ]);

  useEffect(() => {
    const reqId = ++previewReqRef.current;
    // Clear stale cross-format preview immediately when format changes
    setPreview((prev) => (prev && prev.format === format ? prev : null));
    const timer = setTimeout(() => {
      setPreviewLoading(true);
      setPreviewError(null);
      previewExport(requestParams)
        .then((res) => {
          if (reqId === previewReqRef.current) setPreview(res);
        })
        .catch((e) => {
          if (reqId === previewReqRef.current) {
            setPreview(null);
            setPreviewError(e instanceof Error ? e.message : String(e));
          }
        })
        .finally(() => {
          if (reqId === previewReqRef.current) setPreviewLoading(false);
        });
    }, 150);
    return () => clearTimeout(timer);
  }, [requestParams, format]);

  const handleDownload = async () => {
    setDownloading(true);
    setDownloadStatus(null);
    setDownloadError(null);
    try {
      const { blob, filename } = await downloadExport(requestParams);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      setDownloadStatus(`Downloaded ${filename} (${(blob.size / 1024).toFixed(1)} KB)`);
    } catch (e) {
      setDownloadError(e instanceof Error ? e.message : String(e));
    } finally {
      setDownloading(false);
    }
  };

  const matchedPreview = preview && preview.format === format ? preview : null;
  const tokenCoveragePct = Math.round((matchedPreview?.exact_token_id_coverage ?? 0) * 100);

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-base font-semibold text-slate-900 dark:text-white">
            <Sparkles className="h-4 w-4 text-blue-600 dark:text-blue-400" />
            RLVR &amp; Dataset Export Studio
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Zero-drift post-training datasets — export exact token IDs, logprobs, loss masks,
            group-normalized GRPO advantages, DPO pairs, and Zstd Apache Parquet.
          </p>
        </div>
        <button
          type="button"
          disabled={downloading}
          onClick={() => void handleDownload()}
          className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-blue-700 disabled:opacity-50"
        >
          <Download className="h-4 w-4" />
          {downloading ? 'Building Export...' : `Download ${format}`}
        </button>
      </header>

      {downloadStatus && (
        <div
          role="status"
          aria-live="polite"
          className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{downloadStatus}</span>
        </div>
      )}

      {downloadError && (
        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300"
        >
          Download error: {downloadError}
        </div>
      )}

      {previewError && (
        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300"
        >
          Preview error: {previewError}
        </div>
      )}

      {/* Format Selector Cards */}
      <section
        aria-label="Export format selection"
        className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5"
      >
        {FORMAT_CARDS.map((card) => {
          const Icon = card.icon;
          const active = format === card.id;
          return (
            <button
              key={card.id}
              type="button"
              aria-pressed={active}
              onClick={() => setFormat(card.id)}
              className={`rounded-xl border p-3.5 text-left transition ${
                active
                  ? 'border-blue-500 bg-blue-50/70 ring-1 ring-blue-500 dark:border-blue-400 dark:bg-blue-950/40'
                  : 'border-slate-200 bg-white hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900 dark:hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between">
                <Icon
                  className={`h-4 w-4 ${
                    active ? 'text-blue-600 dark:text-blue-400' : 'text-slate-500 dark:text-slate-400'
                  }`}
                />
                <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                  {card.ext}
                </span>
              </div>
              <div className="mt-2 text-xs font-semibold text-slate-900 dark:text-white">
                {card.title}
              </div>
              <div className="mt-0.5 text-[11px] leading-snug text-slate-500 dark:text-slate-400">
                {card.desc}
              </div>
            </button>
          );
        })}
      </section>

      {/* Filters & Live Telemetry */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: Filter Controls */}
        <section className="space-y-3.5 rounded-xl border border-slate-200 bg-white p-4 shadow-xs lg:col-span-4 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-xs font-semibold tracking-wide text-slate-500 uppercase dark:text-slate-400">
            Curation Filters
          </h2>

          {!isDpo && (
            <div>
              <label
                htmlFor="export-project"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Project
              </label>
              <select
                id="export-project"
                value={project}
                onChange={(e) => setProject(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              >
                <option value="">All Projects</option>
                {knownProjects.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div>
            <label
              htmlFor="export-dataset"
              className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
            >
              Dataset
            </label>
            <select
              id="export-dataset"
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
            >
              <option value="">All Datasets</option>
              {datasets.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          {isDpo ? (
            <div>
              <label
                htmlFor="export-min-margin"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Minimum Reward Margin (chosen − rejected)
              </label>
              <input
                id="export-min-margin"
                type="number"
                step="0.1"
                min="0"
                value={minMargin}
                onChange={(e) => setMinMargin(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              />
            </div>
          ) : (
            <div>
              <label
                htmlFor="export-min-reward"
                className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300"
              >
                Minimum Reward (optional)
              </label>
              <input
                id="export-min-reward"
                type="number"
                step="0.1"
                value={minReward}
                onChange={(e) => setMinReward(e.target.value)}
                placeholder="e.g. 0.0 (leave blank for all)"
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
              />
            </div>
          )}

          {isGrpoLike && (
            <>
              <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-xs dark:border-slate-800 dark:bg-slate-800/40">
                <input
                  type="checkbox"
                  checked={nonzeroVarianceOnly}
                  onChange={(e) => setNonzeroVarianceOnly(e.target.checked)}
                  className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                />
                <span>
                  <strong className="block text-slate-800 dark:text-slate-100">
                    Drop Zero-Variance Groups
                  </strong>
                  <span className="text-[11px] text-slate-500 dark:text-slate-400">
                    Skip GRPO groups where all rollouts have identical reward (zero gradient).
                  </span>
                </span>
              </label>

              <label className="flex cursor-pointer items-start gap-2.5 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-xs dark:border-slate-800 dark:bg-slate-800/40">
                <input
                  type="checkbox"
                  checked={requireTokenIds}
                  onChange={(e) => setRequireTokenIds(e.target.checked)}
                  className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                />
                <span>
                  <strong className="block text-slate-800 dark:text-slate-100">
                    Require Exact token_ids
                  </strong>
                  <span className="text-[11px] text-slate-500 dark:text-slate-400">
                    Enforce zero tokenization drift by filtering to rollouts with captured token IDs.
                  </span>
                </span>
              </label>
            </>
          )}
        </section>

        {/* Right: Live Preview Stats & Sample Payload */}
        <section className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-4 shadow-xs lg:col-span-8 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold tracking-wide text-slate-500 uppercase dark:text-slate-400">
              Live Export Preview
            </h2>
            {previewLoading && (
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                Updating preview...
              </span>
            )}
          </div>

          {!matchedPreview ? (
            <div className="py-10 text-center text-xs text-slate-500 dark:text-slate-400">
              {previewLoading ? 'Loading preview...' : 'Select filters to preview export payload.'}
            </div>
          ) : (
            <>
              {isDpo ? (
                <div className="grid grid-cols-2 gap-3">
                  <PreviewMetric
                    label="Mined DPO Preference Pairs"
                    value={String(matchedPreview.pair_count ?? 0)}
                    accent="blue"
                  />
                  <PreviewMetric
                    label="Effective Minimum Margin"
                    value={`≥ ${(requestParams.min_margin ?? 0.2).toFixed(2)}`}
                    accent="emerald"
                  />
                </div>
              ) : isParquet ? (
                <div className="grid grid-cols-3 gap-3">
                  <PreviewMetric
                    label="Matching Runs"
                    value={String(matchedPreview.runs_count ?? 0)}
                    accent="blue"
                  />
                  <PreviewMetric
                    label="Matching Steps"
                    value={String(matchedPreview.steps_count ?? 0)}
                    accent="emerald"
                  />
                  <PreviewMetric label="Codec" value="Arrow + Zstd" />
                </div>
              ) : (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <PreviewMetric
                      label="Candidate Runs"
                      value={String(matchedPreview.total_candidate_runs ?? 0)}
                    />
                    <PreviewMetric
                      label="Exported Records"
                      value={String(matchedPreview.exported_records ?? 0)}
                      accent="blue"
                    />
                    <PreviewMetric
                      label="Kept / Dropped Groups"
                      value={`${matchedPreview.kept_groups ?? 0} / ${matchedPreview.dropped_zero_variance_groups ?? 0}`}
                      accent="emerald"
                    />
                    <PreviewMetric
                      label="Exported Tokens"
                      value={formatTokens(matchedPreview.total_tokens_exported ?? 0)}
                    />
                  </div>

                  {/* Exact token_ids coverage bar */}
                  <div className="rounded-lg bg-slate-50 p-3 text-xs dark:bg-slate-800/50">
                    <div className="mb-1 flex items-center justify-between">
                      <span className="font-medium text-slate-600 dark:text-slate-300">
                        Exact <code>token_ids</code> Coverage (Zero Retokenization Drift)
                      </span>
                      <span className="font-mono-num font-semibold text-blue-600 dark:text-blue-400">
                        {tokenCoveragePct}%
                      </span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
                      <div
                        className="h-full rounded-full bg-blue-600 transition-all"
                        style={{ width: `${tokenCoveragePct}%` }}
                      />
                    </div>
                  </div>
                </div>
              )}

              <div>
                <div className="mb-1.5 text-[11px] font-semibold text-slate-500 uppercase dark:text-slate-400">
                  Sample Records ({matchedPreview.sample?.length ?? 0} shown)
                </div>
                <pre className="max-h-72 overflow-auto rounded-lg bg-slate-950 p-3.5 font-mono text-[11px] text-slate-100">
                  {JSON.stringify(matchedPreview.sample ?? [], null, 2)}
                </pre>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}

function PreviewMetric({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: 'blue' | 'emerald';
}) {
  const cls =
    accent === 'blue'
      ? 'text-blue-600 dark:text-blue-400'
      : accent === 'emerald'
        ? 'text-emerald-600 dark:text-emerald-400'
        : 'text-slate-900 dark:text-white';
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5 dark:border-slate-800 dark:bg-slate-800/40">
      <div className="text-[11px] text-slate-500 dark:text-slate-400">{label}</div>
      <div className={`font-mono-num mt-0.5 text-lg font-semibold ${cls}`}>{value}</div>
    </div>
  );
}
