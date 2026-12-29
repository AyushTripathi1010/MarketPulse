/**
 * Typed API client for the api_gateway.
 *
 * Every function:
 *  - Returns the typed payload OR throws ApiError.
 *  - Uses fetch (not axios — Next.js 15 ships with a fetch wrapper that
 *    integrates with React Server Components and the built-in cache).
 *  - Defaults to no-store cache so the dashboard always shows fresh data;
 *    callers can override per call when stale-while-revalidate is fine.
 *
 * Why server-only vs client-only matters in Next.js 15:
 *  - Server Components call these directly with `await getLatestForecast(...)`.
 *    The fetch happens server-side; the user's browser never sees the API
 *    URL. This is good for hiding the gateway URL pattern + avoiding CORS.
 *  - Client Components need to call from the browser (e.g. on a button
 *    click). In that case we use NEXT_PUBLIC_API_BASE_URL which IS shipped
 *    to the browser at build time.
 *
 * For Phase 8 we use the same client in both contexts for simplicity.
 * If we ever need server-only paths (auth tokens, etc.) we'd split into
 * api.server.ts vs api.client.ts.
 */

import type {
  BacktestMetrics,
  BacktestResponse,
  LatestForecastResponse,
  ReportBody,
  ReportSummary,
  TraceUrlResponse,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8007";

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly path: string,
    message: string,
  ) {
    super(`API ${status} ${path}: ${message}`);
    this.name = "ApiError";
  }
}

/** Internal fetch wrapper — single failure handling site. */
async function apiFetch<T>(
  path: string,
  init?: RequestInit & { cache?: RequestCache },
): Promise<T> {
  const url = `${API_BASE}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      // Don't cache by default — dashboard wants fresh.
      cache: init?.cache ?? "no-store",
      headers: {
        "content-type": "application/json",
        ...(init?.headers ?? {}),
      },
    });
  } catch (e) {
    // Network-level failure (DNS, refused, etc.). Wrap so callers
    // get a typed ApiError rather than a raw TypeError.
    throw new ApiError(0, path, e instanceof Error ? e.message : String(e));
  }

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body?.detail ?? body?.error ?? detail;
    } catch {
      // Body isn't JSON — fall back to statusText.
    }
    throw new ApiError(response.status, path, detail);
  }

  return (await response.json()) as T;
}

/** Latest forecast (+ optional critique) for one ticker. */
export async function getLatestForecast(
  ticker: string,
  horizonHours = 4,
): Promise<LatestForecastResponse> {
  return apiFetch<LatestForecastResponse>(
    `/forecast/${encodeURIComponent(ticker)}?horizon_hours=${horizonHours}`,
  );
}

/** List recent reports. Empty array when the backend has no S3 bucket. */
export async function listReports(limit = 20): Promise<ReportSummary[]> {
  return apiFetch<ReportSummary[]>(`/reports?limit=${limit}`);
}

/** Fetch the markdown body of one intelligence brief by S3 key. */
export async function getReportBody(s3Key: string): Promise<ReportBody> {
  return apiFetch<ReportBody>(
    `/reports/body?s3_key=${encodeURIComponent(s3Key)}`,
  );
}

/** Kick off a backtest run. */
export async function runBacktest(args: {
  ticker: string;
  startDate: string;
  endDate: string;
  horizonHours?: number;
}): Promise<BacktestResponse> {
  return apiFetch<BacktestResponse>("/backtest", {
    method: "POST",
    body: JSON.stringify({
      ticker: args.ticker,
      start_date: args.startDate,
      end_date: args.endDate,
      horizon_hours: args.horizonHours ?? 4,
    }),
  });
}

/** Get the Langfuse URL to embed for a trace. */
export async function getTraceUrl(traceId: string): Promise<TraceUrlResponse> {
  return apiFetch<TraceUrlResponse>(
    `/traces/${encodeURIComponent(traceId)}`,
  );
}

/** Re-export for components that want to format metric values. */
export function formatPercent(x: number, digits = 1): string {
  const sign = x > 0 ? "+" : "";
  return `${sign}${(x * 100).toFixed(digits)}%`;
}

export function formatPrice(x: number): string {
  return `$${x.toFixed(2)}`;
}

/** Tiny synthetic data builder for local dev when the api_gateway is down. */
export function buildMockForecast(ticker: string): LatestForecastResponse {
  const base = 100 + (ticker.charCodeAt(0) % 100);
  return {
    ticker,
    fetched_at: new Date().toISOString(),
    forecast: {
      ticker,
      predicted_at: new Date().toISOString(),
      horizon_hours: 4,
      predicted_price: base * 1.003,
      confidence_low: base * 0.998,
      confidence_high: base * 1.008,
      attention_weights: {},
    },
    critique: {
      regime: {
        label: "sideways",
        confidence: 0.6,
        classified_at: new Date().toISOString(),
      },
      analogues: [],
      confidence: "MEDIUM",
      reasoning:
        "Mock data — backend unavailable. Start docker-compose and the api_gateway service to see real predictions.",
    },
  };
}

// Re-export commonly-used types from a single import site.
export type { BacktestMetrics, BacktestResponse };
