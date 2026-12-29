/**
 * Home page — grid of every supported ticker with its latest forecast.
 *
 * This is a Server Component (no "use client" directive). Next.js 15
 * renders it on the server, awaits every fetch in parallel via
 * Promise.allSettled, and ships only the final HTML to the browser.
 * The user sees the dashboard with data already loaded — no spinner
 * flash, no fetch waterfall.
 *
 * Why allSettled instead of all? If ONE ticker's gateway call fails,
 * the other six should still render. With Promise.all a single
 * rejection takes down the whole page.
 */
import ForecastCard from "@/components/ForecastCard";
import { buildMockForecast, getLatestForecast } from "@/lib/api";
import { SUPPORTED_TICKERS } from "@/lib/tickers";
import type { LatestForecastResponse } from "@/lib/types";

async function loadForTicker(
  ticker: string,
): Promise<{ data: LatestForecastResponse; mocked: boolean }> {
  try {
    const data = await getLatestForecast(ticker);
    return { data, mocked: false };
  } catch {
    // Backend down OR not yet running. Show a mock card so the dashboard
    // is at least visually meaningful out-of-the-box. The card carries a
    // visible 'mock data' banner so the user knows. We intentionally drop
    // the error value here — the mock fallback makes it a non-event for
    // the user, and the fetch helper already logged details.
    return { data: buildMockForecast(ticker), mocked: true };
  }
}

export default async function HomePage() {
  // Promise.all is fine here because loadForTicker NEVER throws (it
  // catches and falls back to mock data). Saves a level of mapping.
  const results = await Promise.all(
    SUPPORTED_TICKERS.map((t) => loadForTicker(t)),
  );

  const anyMocked = results.some((r) => r.mocked);

  return (
    <>
      <header className="mb-6">
        <h1 className="text-2xl font-bold text-white">
          Live forecasts
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Latest predictions across all supported tickers. Refreshed on
          every page load.
        </p>
        {anyMocked && (
          <div className="mt-3 rounded-md border border-caution/40 bg-caution/10 px-3 py-2 text-xs text-caution">
            One or more services were unreachable — showing mock data
            where the backend didn&apos;t respond. Start docker-compose
            for live data.
          </div>
        )}
      </header>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {results.map(({ data }) => (
          <ForecastCard key={data.ticker} data={data} />
        ))}
      </div>
    </>
  );
}
