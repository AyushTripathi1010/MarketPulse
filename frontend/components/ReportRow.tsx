"use client";
/**
 * One row in the /reports list. Collapsible — clicking expands and fetches
 * the markdown body from /reports/body. The fetch is lazy (triggered on
 * first expand) so listing a page of 50 reports doesn't pull 50 bodies.
 *
 * We intentionally render the markdown with a VERY small subset of
 * formatting (line-break-preserving, no HTML sanitizer). Full MD rendering
 * via react-markdown + sanitizer is a Phase 10 upgrade — the body text is
 * written by our own cron Lambda, not user input, so the XSS attack surface
 * is low, but we still refuse to use `dangerouslySetInnerHTML` without
 * sanitization and wait for the dedicated upgrade.
 */
import { useState } from "react";

import { getReportBody } from "@/lib/api";
import type { ReportSummary } from "@/lib/types";

export default function ReportRow({ report }: { report: ReportSummary }) {
  const [open, setOpen] = useState(false);
  const [markdown, setMarkdown] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function onToggle() {
    const next = !open;
    setOpen(next);
    if (next && markdown === null && !loading) {
      setLoading(true);
      setError(null);
      try {
        const body = await getReportBody(report.s3_key);
        setMarkdown(body.markdown);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    }
  }

  return (
    <li className="rounded-md border border-ink-600 bg-ink-800 hover:bg-ink-700/60">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-center justify-between px-4 py-3 text-left"
      >
        <div>
          <span className="font-mono text-sm font-semibold text-white">
            {report.ticker}
          </span>
          <span className="ml-3 text-xs text-slate-400">
            {new Date(report.generated_at).toLocaleString()}
          </span>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-500">
          <span>trace: {report.trace_id.slice(0, 8)}</span>
          <span aria-hidden="true">{open ? "▴" : "▾"}</span>
        </div>
      </button>

      {open && (
        <div className="border-t border-ink-600 px-4 py-3 text-sm text-slate-200">
          {loading && (
            <p className="text-slate-400">Loading…</p>
          )}
          {error && (
            <p className="rounded-md border border-negative/40 bg-negative/10 px-3 py-2 text-negative">
              Could not load report body: {error}
            </p>
          )}
          {markdown !== null && (
            // Preserving line breaks + monospace for the raw markdown is
            // honest about what this is: a brief written by an LLM, pulled
            // straight from S3. Full MD rendering (headings, lists, etc.)
            // can be added with `react-markdown` + `rehype-sanitize` in
            // Phase 10 without changing this component's contract.
            <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-200">
              {markdown}
            </pre>
          )}
        </div>
      )}
    </li>
  );
}
