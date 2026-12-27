import { useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, Download } from 'lucide-react';
import { downloadExport, formatTokens, previewExport } from '../api';
import type {
  ExportFormat,
  ExportPreviewResponse,
  ExportRequestParams,
  RunSummary,
} from '../types';
import { JsonHighlight } from './JsonHighlight';

interface ExportStudioProps {
  runs: RunSummary[];
  knownProjects: string[];
}

const FORMAT_TABS: Array<{ id: ExportFormat; title: string; ext: string; note: string }> = [
  {
    id: 'grpo_jsonl',
    title: 'GRPO / RLVR JSONL',
    ext: '.jsonl',
    note: 'Group-normalized advantages, exact token_ids, logprobs & loss_mask',
  },
  {
    id: 'rlpack',
    title: 'Binary RLPack',
    ext: '.rlpack',
    note: 'Zero-drift ZigZag/LEB128 + fp16 + bit-packed tensor archive',
  },
  {
    id: 'dpo_jsonl',
    title: 'DPO Pairs',
    ext: '.jsonl',
    note: 'Chosen vs rejected rollouts mined per task with reward margin',
  },
  {
    id: 'parquet_runs',
    title: 'Apache Parquet (Runs)',
    ext: '.parquet',
    note: 'Zstd Arrow columnar runs table for DuckDB / Polars',
  },
  {
    id: 'parquet_steps',
    title: 'Apache Parquet (Steps)',
    ext: '.parquet',
    note: 'Full step waterfall + reconstructed prompts + exact RL tensors',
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
    }, 120);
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
  const activeTabMeta = FORMAT_TABS.find((t) => t.id === format)!;
  const tokenCoveragePct = Math.round((matchedPreview?.exact_token_id_coverage ?? 0) * 100);

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      {/* Top Format Underline Tab Bar + Primary Download Action */}
      <div className="flex h-10 shrink-0 items-center justify-between gap-3 border-b border-zinc-200 bg-[var(--surface-subtle)] px-4 dark:border-zinc-800">
        <div
          aria-label="Export format selection"
          className="flex h-full items-center gap-1 overflow-x-auto"
        >
          {FORMAT_TABS.map((t) => {
            const active = format === t.id;
            return (
              <button
                key={t.id}
                type="button"
                aria-pressed={active}
                onClick={() => setFormat(t.id)}
                className={`h-full shrink-0 border-b-2 px-2.5 text-[12px] font-medium transition-colors ${
                  active
                    ? 'border-teal-600 text-zinc-950 dark:border-teal-400 dark:text-zinc-50'
                    : 'border-transparent text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200'
                }`}
              >
                {t.title}
                <span className="ml-1 font-mono text-[10px] text-zinc-400">{t.ext}</span>
              </button>
            );
          })}
        </div>

        <button
          type="button"
          disabled={downloading}
          onClick={() => void handleDownload()}
          className="inline-flex h-7 shrink-0 items-center gap-1.5 rounded-md bg-zinc-900 px-3 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
        >
          <Download className="h-3.5 w-3.5" />
          {downloading ? 'Exporting...' : `Export ${activeTabMeta.ext}`}
        </button>
      </div>

      {downloadStatus && (
        <div
          role="status"
          aria-live="polite"
          className="flex shrink-0 items-center gap-2 border-b border-emerald-500/25 bg-emerald-50/50 px-4 py-1.5 text-xs text-emerald-800 dark:bg-emerald-950/25 dark:text-emerald-300"
        >
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
          <span>{downloadStatus}</span>
        </div>
      )}

      {(downloadError || previewError) && (
        <div
          role="alert"
          className="shrink-0 border-b border-red-200 bg-red-50 px-4 py-1.5 text-xs text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300"
        >
          {downloadError ?? previewError}
        </div>
      )}

      {/* Edge-to-Edge Split: Left Filter Rail + Right Live Preview */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        <aside className="w-72 shrink-0 space-y-4 overflow-y-auto border-r border-zinc-200 bg-[var(--surface-subtle)] p-4 dark:border-zinc-800">
          <div>
            <div className="text-[11px] font-semibold tracking-wider text-zinc-500 uppercase">
              Format
            </div>
            <p className="mt-1 text-[11.5px] leading-relaxed text-zinc-600 dark:text-zinc-400">
              {activeTabMeta.note}
            </p>
          </div>

          <div className="space-y-3 border-t border-zinc-200 pt-3 dark:border-zinc-800">
            <div className="text-[11px] font-semibold tracking-wider text-zinc-500 uppercase">
              Curation Filters
            </div>

            {!isDpo && (
              <div>
                <label
                  htmlFor="export-project"
                  className="mb-1 block text-[11.5px] font-medium text-zinc-700 dark:text-zinc-300"
                >
                  Project
                </label>
                <select
                  id="export-project"
                  value={project}
                  onChange={(e) => setProject(e.target.value)}
                  className="h-7 w-full rounded-md border border-zinc-200 bg-white px-2 text-xs text-zinc-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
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
                className="mb-1 block text-[11.5px] font-medium text-zinc-700 dark:text-zinc-300"
              >
                Dataset
              </label>
              <select
                id="export-dataset"
                value={dataset}
                onChange={(e) => setDataset(e.target.value)}
                className="h-7 w-full rounded-md border border-zinc-200 bg-white px-2 text-xs text-zinc-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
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
                  className="mb-1 block text-[11.5px] font-medium text-zinc-700 dark:text-zinc-300"
                >
                  Min Reward Margin
                </label>
                <input
                  id="export-min-margin"
                  type="number"
                  step="0.1"
                  min="0"
                  value={minMargin}
                  onChange={(e) => setMinMargin(e.target.value)}
                  className="h-7 w-full rounded-md border border-zinc-200 bg-white px-2 font-mono text-xs text-zinc-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
                />
              </div>
            ) : (
              <div>
                <label
                  htmlFor="export-min-reward"
                  className="mb-1 block text-[11.5px] font-medium text-zinc-700 dark:text-zinc-300"
                >
                  Min Reward (optional)
                </label>
                <input
                  id="export-min-reward"
                  type="number"
                  step="0.1"
                  value={minReward}
                  onChange={(e) => setMinReward(e.target.value)}
                  placeholder="Any"
                  className="h-7 w-full rounded-md border border-zinc-200 bg-white px-2 font-mono text-xs text-zinc-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
                />
              </div>
            )}

            {isGrpoLike && (
              <div className="space-y-2 pt-1">
                <label className="flex cursor-pointer items-start gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={nonzeroVarianceOnly}
                    onChange={(e) => setNonzeroVarianceOnly(e.target.checked)}
                    className="mt-0.5 accent-teal-600"
                  />
                  <span>
                    <span className="block font-medium text-zinc-800 dark:text-zinc-200">
                      Drop Zero-Variance Groups
                    </span>
                    <span className="text-[11px] text-zinc-500">
                      Skip groups with identical rewards (zero GRPO gradient).
                    </span>
                  </span>
                </label>

                <label className="flex cursor-pointer items-start gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={requireTokenIds}
                    onChange={(e) => setRequireTokenIds(e.target.checked)}
                    className="mt-0.5 accent-teal-600"
                  />
                  <span>
                    <span className="block font-medium text-zinc-800 dark:text-zinc-200">
                      Require Exact token_ids
                    </span>
                    <span className="text-[11px] text-zinc-500">
                      Guarantee 0% retokenization drift.
                    </span>
                  </span>
                </label>
              </div>
            )}
          </div>
        </aside>

        {/* Right Live Preview Workbench */}
        <section className="flex min-w-0 flex-1 flex-col overflow-hidden bg-[var(--surface-canvas)]">
          {!matchedPreview ? (
            <div className="flex flex-1 items-center justify-center text-xs text-zinc-500">
              {previewLoading ? 'Computing live export preview...' : 'Select filters to preview.'}
            </div>
          ) : (
            <>
              {/* Top Metric Strip */}
              {isDpo ? (
                <div className="grid shrink-0 grid-cols-2 divide-x divide-zinc-200 border-b border-zinc-200 dark:divide-zinc-800 dark:border-zinc-800">
                  <PreviewCell
                    label="Mined DPO Pairs"
                    value={String(matchedPreview.pair_count ?? 0)}
                    accent
                  />
                  <PreviewCell
                    label="Effective Min Margin"
                    value={`≥ ${(requestParams.min_margin ?? 0.2).toFixed(2)}`}
                  />
                </div>
              ) : isParquet ? (
                <div className="grid shrink-0 grid-cols-3 divide-x divide-zinc-200 border-b border-zinc-200 dark:divide-zinc-800 dark:border-zinc-800">
                  <PreviewCell
                    label="Matching Runs"
                    value={String(matchedPreview.runs_count ?? 0)}
                    accent
                  />
                  <PreviewCell
                    label="Matching Steps"
                    value={String(matchedPreview.steps_count ?? 0)}
                  />
                  <PreviewCell label="Codec" value="Arrow + Zstd" />
                </div>
              ) : (
                <div className="shrink-0 border-b border-zinc-200 dark:border-zinc-800">
                  <div className="grid grid-cols-2 divide-x divide-y divide-zinc-200 sm:grid-cols-4 sm:divide-y-0 dark:divide-zinc-800">
                    <PreviewCell
                      label="Candidate Runs"
                      value={String(matchedPreview.total_candidate_runs ?? 0)}
                    />
                    <PreviewCell
                      label="Exported Records"
                      value={String(matchedPreview.exported_records ?? 0)}
                      accent
                    />
                    <PreviewCell
                      label="Kept / Dropped Groups"
                      value={`${matchedPreview.kept_groups ?? 0} / ${matchedPreview.dropped_zero_variance_groups ?? 0}`}
                    />
                    <PreviewCell
                      label="Exported Tokens"
                      value={formatTokens(matchedPreview.total_tokens_exported ?? 0)}
                    />
                  </div>
                  <div className="flex items-center gap-3 border-t border-zinc-100 bg-[var(--surface-subtle)] px-4 py-2 text-[11px] dark:border-zinc-800/80">
                    <span className="text-zinc-600 dark:text-zinc-400">
                      Exact <code className="font-mono">token_ids</code> coverage
                    </span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                      <div
                        className="h-full rounded-full bg-teal-600 transition-all dark:bg-teal-400"
                        style={{ width: `${tokenCoveragePct}%` }}
                      />
                    </div>
                    <span className="font-mono-num font-semibold text-teal-700 dark:text-teal-400">
                      {tokenCoveragePct}%
                    </span>
                  </div>
                </div>
              )}

              {/* Syntax-Highlighted Sample Payload */}
              <div className="flex min-h-0 flex-1 flex-col overflow-hidden p-4">
                <div className="mb-2 flex items-center justify-between text-[11px] text-zinc-500">
                  <span className="font-semibold tracking-wider uppercase">
                    Sample Records ({matchedPreview.sample?.length ?? 0} shown)
                  </span>
                  {previewLoading && <span>Refreshing...</span>}
                </div>
                <div className="min-h-0 flex-1 overflow-hidden">
                  <JsonHighlight
                    value={matchedPreview.sample ?? []}
                    maxHeightClass="h-full max-h-full"
                  />
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}

function PreviewCell({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: boolean;
}) {
  return (
    <div className="px-4 py-2.5">
      <div className="text-[10.5px] text-zinc-500 dark:text-zinc-400">{label}</div>
      <div
        className={`font-mono-num text-[15px] font-semibold ${
          accent ? 'text-teal-700 dark:text-teal-400' : 'text-zinc-900 dark:text-zinc-100'
        }`}
      >
        {value}
      </div>
    </div>
  );
}
