"use client";
/**
 * Backtest page — interactive form that POSTs to /backtest and renders metrics.
 *
 * Client Component because we need useState + form submission. The
 * "use client" directive at the top is the trigger; everything below
 * runs in the browser.
 */
import { useState } from "react";

import { formatPercent, runBacktest } from "@/lib/api";
import type { BacktestMetrics, BacktestResponse } from "@/lib/api";
import { SUPPORTED_TICKERS } from "@/lib/tickers";

const DEFAULT_FORM = {
  ticker: "AAPL",
  startDate: "2025-11-01",
  endDate: "2026-05-01",
  horizonHours: 4,
};

export default function BacktestPage() {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<BacktestResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function onSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const r = await runBacktest(form);
      setResult(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <header className="mb-6">
        <h1 className="text-2xl font-bold text-white">Walk-forward backtest</h1>
        <p className="mt-1 text-sm text-slate-400">
          Replay the forecast pipeline over a historical window. Reports
          Sharpe, drawdown, hit rate, and MAE.
        </p>
      </header>

      <form
        onSubmit={onSubmit}
        className="mb-8 grid gap-4 rounded-lg border border-ink-600 bg-ink-800 p-5 sm:grid-cols-4"
      >
        <label className="text-sm">
          <span className="block text-xs uppercase tracking-wide text-slate-400">
            Ticker
          </span>
          <select
            value={form.ticker}
            onChange={(e) => setForm({ ...form, ticker: e.target.value })}
            className="mt-1 w-full rounded-md border border-ink-600 bg-ink-900 px-3 py-2 text-white"
          >
            {SUPPORTED_TICKERS.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          <span className="block text-xs uppercase tracking-wide text-slate-400">
            Start
          </span>
          <input
            type="date"
            value={form.startDate}
            onChange={(e) => setForm({ ...form, startDate: e.target.value })}
            className="mt-1 w-full rounded-md border border-ink-600 bg-ink-900 px-3 py-2 text-white"
          />
        </label>
        <label className="text-sm">
          <span className="block text-xs uppercase tracking-wide text-slate-400">
            End
          </span>
          <input
            type="date"
            value={form.endDate}
            onChange={(e) => setForm({ ...form, endDate: e.target.value })}
            className="mt-1 w-full rounded-md border border-ink-600 bg-ink-900 px-3 py-2 text-white"
          />
        </label>
        <label className="text-sm">
          <span className="block text-xs uppercase tracking-wide text-slate-400">
            Horizon (hours)
          </span>
          <input
            type="number"
            min={1}
            max={24}
            value={form.horizonHours}
            onChange={(e) =>
              setForm({ ...form, horizonHours: Number(e.target.value) })
            }
            className="mt-1 w-full rounded-md border border-ink-600 bg-ink-900 px-3 py-2 text-white"
          />
        </label>
        <div className="sm:col-span-4">
          <button
            type="submit"
            disabled={loading}
            className="rounded-md bg-positive px-4 py-2 text-sm font-semibold text-ink-900 transition hover:bg-positive/90 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Running…" : "Run backtest"}
          </button>
        </div>
      </form>

      {error && (
        <div className="mb-4 rounded-md border border-negative/40 bg-negative/10 px-3 py-2 text-sm text-negative">
          {error}
        </div>
      )}

      {result && <MetricsCard metrics={result.metrics} bars={result.num_bars} />}
    </>
  );
}

function MetricsCard({
  metrics,
  bars,
}: {
  metrics: BacktestMetrics;
  bars: number;
}) {
  // Color the Sharpe by tier — green > 1, amber 0–1, rose negative.
  const sharpeColor =
    metrics.sharpe > 1
      ? "text-positive"
      : metrics.sharpe > 0
        ? "text-caution"
        : "text-negative";

  return (
    <section className="rounded-lg border border-ink-600 bg-ink-800 p-5">
      <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-300">
        Results · {bars} bars
      </h2>
      <dl className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-4">
        <Stat label="Total return" value={formatPercent(metrics.total_return)} />
        <Stat
          label="Sharpe"
          value={metrics.sharpe.toFixed(3)}
          className={sharpeColor}
        />
        <Stat
          label="Max drawdown"
          value={formatPercent(metrics.max_drawdown)}
          className="text-negative"
        />
        <Stat
          label="Hit rate"
          value={formatPercent(metrics.hit_rate, 1)}
        />
        <Stat label="Win rate" value={formatPercent(metrics.win_rate, 1)} />
        <Stat label="MAE" value={`$${metrics.mae.toFixed(2)}`} />
        <Stat label="Trades" value={String(metrics.num_trades)} />
      </dl>
    </section>
  );
}

function Stat({
  label,
  value,
  className = "",
}: {
  label: string;
  value: string;
  className?: string;
}) {
  return (
    <div>
      <dt className="text-xs uppercase tracking-wide text-slate-400">{label}</dt>
      <dd className={`mt-0.5 font-mono text-lg text-white ${className}`}>{value}</dd>
    </div>
  );
}
