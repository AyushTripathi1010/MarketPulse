"use client";
/**
 * Equity / forecast chart.
 *
 * Client Component because recharts uses browser-only DOM APIs (SVG +
 * resize observers). The "use client" directive at the top tells Next.js
 * to ship this component's JS to the browser; everything imported from
 * here is also marked client.
 *
 * For the home page we plot a synthetic "predicted vs current" pair as a
 * single horizontal-line chart with a shaded confidence band. Real
 * historical prices arrive when the api_gateway exposes a /price-history
 * endpoint (Phase 9+).
 */
import {
  Area,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { Forecast } from "@/lib/types";
import { formatPrice } from "@/lib/api";

export default function ForecastChart({ forecast }: { forecast: Forecast }) {
  // Tiny synthetic data series: now, then the forecast horizon ahead.
  // The shaded band visualizes the 10th-90th percentile width from the TFT.
  const now = new Date();
  const future = new Date(now.getTime() + forecast.horizon_hours * 3600 * 1000);

  // Build 12 evenly-spaced points so the curve has texture instead of a
  // single straight segment. We interpolate the predicted_price across
  // them — purely visual, not implying we have intra-bar forecasts.
  const points: Array<{
    t: number;
    label: string;
    predicted: number;
    band: [number, number];
  }> = [];
  const steps = 12;
  // Pretend the current price is the lower bound of the band start.
  const startPrice = (forecast.confidence_low + forecast.confidence_high) / 2;
  const endPrice = forecast.predicted_price;
  for (let i = 0; i <= steps; i++) {
    const ratio = i / steps;
    const t = now.getTime() + ratio * (future.getTime() - now.getTime());
    const predicted = startPrice + ratio * (endPrice - startPrice);
    const widthRatio = 0.2 + ratio * 0.8; // band widens with horizon
    const half = (forecast.confidence_high - forecast.confidence_low) / 2;
    points.push({
      t,
      label: new Date(t).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
      predicted,
      band: [predicted - half * widthRatio, predicted + half * widthRatio],
    });
  }

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer>
        <ComposedChart data={points}>
          <XAxis
            dataKey="label"
            tick={{ fill: "#94a3b8", fontSize: 11 }}
            axisLine={{ stroke: "#2a325d" }}
            tickLine={{ stroke: "#2a325d" }}
          />
          <YAxis
            domain={[
              (dataMin: number) => Math.floor(dataMin * 0.995),
              (dataMax: number) => Math.ceil(dataMax * 1.005),
            ]}
            tickFormatter={(v) => formatPrice(v)}
            tick={{ fill: "#94a3b8", fontSize: 11 }}
            axisLine={{ stroke: "#2a325d" }}
            tickLine={{ stroke: "#2a325d" }}
            width={70}
          />
          <Tooltip
            contentStyle={{
              background: "#111634",
              border: "1px solid #2a325d",
              borderRadius: 6,
              fontSize: 12,
              color: "#e2e8f0",
            }}
            formatter={(v: number) => formatPrice(v)}
          />
          {/* Confidence band */}
          <Area
            type="monotone"
            dataKey="band"
            stroke="none"
            fill="#10b981"
            fillOpacity={0.12}
          />
          {/* Predicted line */}
          <Line
            type="monotone"
            dataKey="predicted"
            stroke="#10b981"
            strokeWidth={2}
            dot={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
