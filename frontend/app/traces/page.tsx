"use client";
/**
 * Traces page — embed a Langfuse trace by ID.
 *
 * The page accepts a trace_id via a small input field. On submit we
 * fetch the public Langfuse URL from the api_gateway and embed it in an
 * iframe. We deliberately DON'T proxy the iframe content — the browser
 * loads it directly from the Langfuse self-host (cheaper, simpler).
 */
import { useState } from "react";

import { getTraceUrl } from "@/lib/api";

const LANGFUSE_FALLBACK =
  process.env.NEXT_PUBLIC_LANGFUSE_PUBLIC_URL ?? "";

export default function TracesPage() {
  const [traceId, setTraceId] = useState("");
  const [embedUrl, setEmbedUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function onLoad() {
    setError(null);
    setEmbedUrl(null);
    if (!traceId.trim()) return;
    try {
      const r = await getTraceUrl(traceId.trim());
      setEmbedUrl(r.langfuse_url);
    } catch (e) {
      // Backend down — fall back to the public Langfuse URL if we have one.
      if (LANGFUSE_FALLBACK) {
        setEmbedUrl(`${LANGFUSE_FALLBACK.replace(/\/$/, "")}/trace/${traceId.trim()}`);
      } else {
        setError(e instanceof Error ? e.message : String(e));
      }
    }
  }

  return (
    <>
      <header className="mb-6">
        <h1 className="text-2xl font-bold text-white">Agent traces</h1>
        <p className="mt-1 text-sm text-slate-400">
          Every orchestrator run records a trace in self-hosted Langfuse.
          Paste a trace ID below to embed it.
        </p>
      </header>

      <div className="mb-6 flex flex-wrap gap-2 rounded-lg border border-ink-600 bg-ink-800 p-4">
        <input
          type="text"
          value={traceId}
          onChange={(e) => setTraceId(e.target.value)}
          placeholder="trace ID (UUID)"
          className="min-w-0 flex-1 rounded-md border border-ink-600 bg-ink-900 px-3 py-2 text-sm text-white"
        />
        <button
          type="button"
          onClick={onLoad}
          className="rounded-md bg-positive px-4 py-2 text-sm font-semibold text-ink-900 hover:bg-positive/90"
        >
          Load trace
        </button>
      </div>

      {error && (
        <div className="mb-4 rounded-md border border-negative/40 bg-negative/10 px-3 py-2 text-sm text-negative">
          {error}
        </div>
      )}

      {embedUrl && (
        <div className="rounded-lg border border-ink-600 bg-ink-800 p-2">
          {/* Langfuse needs an https host AND for the trace to be public
              OR for the embed to carry an auth token. For private hosts
              the iframe will fail to load — we show a link as a fallback. */}
          <iframe
            src={embedUrl}
            className="h-[70vh] w-full rounded-md border-0"
            title={`Langfuse trace ${traceId}`}
          />
          <p className="mt-2 text-xs text-slate-400">
            If the iframe is blank, your Langfuse host may not allow
            embedding. Open the trace directly:{" "}
            <a
              href={embedUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="text-positive underline"
            >
              {embedUrl}
            </a>
          </p>
        </div>
      )}

      {!embedUrl && !error && (
        <p className="rounded-md border border-ink-600 bg-ink-800 px-4 py-3 text-sm text-slate-400">
          Paste a trace ID and press Load. You can find trace IDs in the
          cron Lambda&apos;s CloudWatch logs or in /reports.
        </p>
      )}
    </>
  );
}
