/**
 * Single source of truth for tickers the dashboard shows.
 *
 * Mirrors shared/src/marketplus_shared/constants.py:SUPPORTED_TICKERS.
 * Hand-maintained for the frontend; we could fetch /tickers from the
 * backend instead but for the portfolio scope this is enough.
 */
export const SUPPORTED_TICKERS = [
  "AAPL",
  "MSFT",
  "NVDA",
  "GOOGL",
  "TSLA",
  "BTC-USD",
  "ETH-USD",
] as const;

export type SupportedTicker = (typeof SUPPORTED_TICKERS)[number];
