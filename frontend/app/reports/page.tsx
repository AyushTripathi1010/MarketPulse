/**
 * Reports page — list of recently-generated intelligence briefs.
 *
 * The backend returns S3 keys. In a full deploy the frontend would
 * follow these to fetch the markdown body and render it. For Phase 8
 * we just list them with a download link placeholder.
 */
import { listReports } from "@/lib/api";
import type { ReportSummary } from "@/lib/types";

export default async function ReportsPage() {
  let reports: ReportSummary[] = [];
  let backendOk = true;
  try {
    reports = await listReports(50);
  } catch {
    backendOk = false;
  }

  return (
    <>
      <header className="mb-6">
        <h1 className="text-2xl font-bold text-white">Intelligence briefs</h1>
        <p className="mt-1 text-sm text-slate-400">
          Markdown reports written by the cron pipeline to S3, one per
          ticker per hour.
        </p>
      </header>

      {!backendOk && (
        <div className="rounded-md border border-caution/40 bg-caution/10 px-3 py-2 text-sm text-caution">
          Backend unavailable — showing empty list. Once the api_gateway is
          deployed and SUPPORTED_TICKERS have been processed by the cron,
          reports will populate here.
        </div>
      )}

      {backendOk && reports.length === 0 && (
        <p className="rounded-md border border-ink-600 bg-ink-800 px-4 py-3 text-sm text-slate-400">
          No reports yet. Either the cron hasn&apos;t fired or no S3 bucket
          is configured.
        </p>
      )}

      {reports.length > 0 && (
        <ul className="space-y-2">
          {reports.map((r) => (
            <li
              key={r.s3_key}
              className="flex items-center justify-between rounded-md border border-ink-600 bg-ink-800 px-4 py-3 hover:bg-ink-700/60"
            >
              <div>
                <span className="font-mono text-sm font-semibold text-white">
                  {r.ticker}
                </span>
                <span className="ml-3 text-xs text-slate-400">
                  {new Date(r.generated_at).toLocaleString()}
                </span>
              </div>
              <div className="text-xs text-slate-500">trace: {r.trace_id.slice(0, 8)}</div>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
