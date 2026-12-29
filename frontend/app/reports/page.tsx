/**
 * Reports page — list of recently-generated intelligence briefs.
 *
 * The backend returns S3 keys. Clicking a row expands it and fetches the
 * markdown body via /reports/body (handled in the ReportRow client
 * component — the listing itself is still a server-rendered server
 * component, so initial paint ships with HTML already populated).
 */
import ReportRow from "@/components/ReportRow";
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
          ticker per hour. Click a row to read the full brief.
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
            <ReportRow key={r.s3_key} report={r} />
          ))}
        </ul>
      )}
    </>
  );
}
