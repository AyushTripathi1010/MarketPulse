/**
 * Per-ticker detail page.
 *
 * Dynamic segment: [ticker] becomes a URL parameter. Next.js passes
 * `params` to the page as a Promise (Next 15+ change — used to be sync).
 *
 * Shows the forecast card on top, then a recharts confidence-band plot,
 * then retrieved analogues, then reasoning.
 */
import ForecastCard from "@/components/ForecastCard";
import ForecastChart from "@/components/ForecastChart";
import { buildMockForecast, formatPercent, getLatestForecast } from "@/lib/api";

type Params = Promise<{ ticker: string }>;

export default async function ForecastDetailPage({
  params,
}: {
  params: Params;
}) {
  const { ticker } = await params;
  const tickerUpper = ticker.toUpperCase();

  let data, mocked = false;
  try {
    data = await getLatestForecast(tickerUpper);
  } catch {
    data = buildMockForecast(tickerUpper);
    mocked = true;
  }

  return (
    <div className="space-y-6">
      <ForecastCard data={data} linkToDetail={false} />

      {data.forecast && (
        <section className="rounded-lg border border-ink-600 bg-ink-800 p-5">
          <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-300">
            Predicted band (next {data.forecast.horizon_hours}h)
          </h2>
          <ForecastChart forecast={data.forecast} />
        </section>
      )}

      {data.critique?.analogues && data.critique.analogues.length > 0 && (
        <section className="rounded-lg border border-ink-600 bg-ink-800 p-5">
          <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-300">
            Historical analogues (hybrid RAG)
          </h2>
          <ul className="space-y-3">
            {data.critique.analogues.map((a, i) => (
              <li
                key={`${a.ticker}-${a.occurred_at}-${i}`}
                className="rounded-md border border-ink-600 bg-ink-900 p-3"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono text-slate-300">
                    {a.ticker} · {new Date(a.occurred_at).toLocaleDateString()}
                  </span>
                  <span className="text-slate-400">
                    24h outcome:{" "}
                    <span
                      className={
                        a.outcome_24h_return >= 0
                          ? "text-positive"
                          : "text-negative"
                      }
                    >
                      {formatPercent(a.outcome_24h_return)}
                    </span>
                  </span>
                </div>
                <p className="mt-1 text-sm text-slate-300">
                  {a.news_summary}
                </p>
              </li>
            ))}
          </ul>
        </section>
      )}

      {data.critique?.reasoning && (
        <section className="rounded-lg border border-ink-600 bg-ink-800 p-5">
          <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-300">
            Critic&apos;s reasoning
          </h2>
          <p className="text-sm text-slate-300">{data.critique.reasoning}</p>
        </section>
      )}

      {mocked && (
        <p className="text-xs text-caution">
          Mock data — backend was unreachable for this request.
        </p>
      )}
    </div>
  );
}
