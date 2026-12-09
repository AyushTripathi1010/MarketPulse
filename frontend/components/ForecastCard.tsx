/**
 * Card summarizing one ticker's latest forecast + critique.
 *
 * Used on the home page (grid of tickers) and as the header of the
 * /forecast/[ticker] detail page.
 */
import Link from "next/link";
import RegimeBadge from "@/components/RegimeBadge";
import ConfidenceBadge from "@/components/ConfidenceBadge";
import { formatPrice } from "@/lib/api";
import type { LatestForecastResponse } from "@/lib/types";

export default function ForecastCard({
  data,
  linkToDetail = true,
}: {
  data: LatestForecastResponse;
  linkToDetail?: boolean;
}) {
  const { ticker, forecast, critique } = data;

  // Compose the header. If the forecast is missing (downstream service
  // is down) we still render the card with a "no forecast" state.
  return (
    <article className="rounded-lg border border-ink-600 bg-ink-800 p-5 transition hover:border-ink-700 hover:bg-ink-700/60">
      <header className="flex items-start justify-between gap-3">
        <div>
          {linkToDetail ? (
            <Link
              href={`/forecast/${ticker}`}
              className="font-mono text-xl font-bold text-white hover:text-positive"
            >
              {ticker}
            </Link>
          ) : (
            <span className="font-mono text-xl font-bold text-white">
              {ticker}
            </span>
          )}
        </div>
        <div className="flex flex-col items-end gap-1">
          {critique?.regime && (
            <RegimeBadge
              label={critique.regime.label}
              confidence={critique.regime.confidence}
            />
          )}
          {critique?.confidence && (
            <ConfidenceBadge value={critique.confidence} />
          )}
        </div>
      </header>

      {forecast ? (
        <dl className="mt-4 grid grid-cols-3 gap-3 text-sm">
          <div>
            <dt className="text-xs uppercase tracking-wide text-slate-400">
              Predicted
            </dt>
            <dd className="mt-0.5 font-mono text-lg text-white">
              {formatPrice(forecast.predicted_price)}
            </dd>
          </div>
          <div>
            <dt className="text-xs uppercase tracking-wide text-slate-400">
              80% band
            </dt>
            <dd className="mt-0.5 font-mono text-sm text-slate-300">
              {formatPrice(forecast.confidence_low)}–
              {formatPrice(forecast.confidence_high)}
            </dd>
          </div>
          <div>
            <dt className="text-xs uppercase tracking-wide text-slate-400">
              Horizon
            </dt>
            <dd className="mt-0.5 font-mono text-lg text-white">
              {forecast.horizon_hours}h
            </dd>
          </div>
        </dl>
      ) : (
        <p className="mt-4 text-sm text-slate-500">
          Forecast service unavailable.
        </p>
      )}

      {critique?.reasoning && (
        <p className="mt-4 line-clamp-3 text-sm text-slate-400">
          {critique.reasoning}
        </p>
      )}
    </article>
  );
}
