/**
 * TypeScript mirror of the Pydantic models in shared/src/marketplus_shared/models.py.
 *
 * These types describe the WIRE FORMAT — what the api_gateway returns to
 * us as JSON. Keep them in sync with the Python models. Drift causes
 * silent runtime bugs that TypeScript can't catch (we trust the network
 * boundary).
 *
 * In a bigger project we'd auto-generate these from the OpenAPI schema
 * the FastAPI app emits at /openapi.json. For our scale, hand-maintained
 * is fine — the models are stable and the generation toolchain
 * (openapi-typescript) adds a build step and a class of weird-looking
 * generated names.
 */

/**
 * Mirrors `shared/src/marketplus_shared/models.py::RegimeLabel`.
 *
 * Two generations coexist:
 *   - v1 direction regimes ("bull" | "bear" | "sideways") — produced by the
 *     legacy Phi-3 direction classifier. Kept because the RAG seed corpus is
 *     tagged with them.
 *   - v2 volatility regimes ("vol_low" | "vol_med" | "vol_high") — produced
 *     by the vol-regime classifier (Phase 4 v2 pivot). Emitted when the
 *     critic has HF_VOL_REGIME_MODEL_ID set.
 */
export type RegimeLabel =
  | "bull"
  | "bear"
  | "sideways"
  | "vol_low"
  | "vol_med"
  | "vol_high";

export type Confidence = "HIGH" | "MEDIUM" | "LOW" | "UNKNOWN";

export interface Regime {
  label: RegimeLabel;
  confidence: number; // 0-1
  classified_at: string; // ISO datetime
}

export interface HistoricalAnalogue {
  ticker: string;
  occurred_at: string;
  regime_then: RegimeLabel;
  outcome_24h_return: number;
  news_summary: string;
  similarity_score: number;
}

export interface Forecast {
  ticker: string;
  predicted_at: string;
  horizon_hours: number;
  predicted_price: number;
  confidence_low: number;
  confidence_high: number;
  // Optional — may be null for pre-field forecasts. When present, the
  // frontend can render the forecast relative to the anchor price.
  last_close?: number | null;
  attention_weights: Record<string, number>;
}

export interface Critique {
  regime: Regime;
  analogues: HistoricalAnalogue[];
  confidence: Confidence;
  reasoning: string;
}

export interface LatestForecastResponse {
  ticker: string;
  fetched_at: string;
  forecast: Forecast | null;
  critique: Critique | null;
}

export interface ReportSummary {
  ticker: string;
  generated_at: string;
  s3_key: string;
  trace_id: string;
  confidence: string;
}

export interface ReportBody {
  s3_key: string;
  ticker: string;
  generated_at: string | null;
  markdown: string;
}

export interface TraceUrlResponse {
  trace_id: string;
  langfuse_url: string;
}

export interface BacktestMetrics {
  total_return: number;
  sharpe: number;
  max_drawdown: number;
  hit_rate: number;
  win_rate: number;
  mae: number;
  num_trades: number;
}

export interface BacktestResponse {
  ticker: string;
  metrics: BacktestMetrics;
  num_bars: number;
  report_uri: string;
  json_uri: string;
  equity_curve_uri: string;
}
