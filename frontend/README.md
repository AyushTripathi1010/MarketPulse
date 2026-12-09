# MarketPulse — Frontend (Next.js 15)

The dashboard. Live forecasts, agent traces, backtest results, intelligence-brief listing.

## Stack

- **Next.js 15.5** (App Router, Server Components)
- **React 19**
- **TypeScript** strict mode
- **Tailwind CSS 3**
- **recharts** for the equity / forecast plots

Everything is server-rendered by default — Server Components fetch the api_gateway, return finished HTML. Client Components are only `BacktestPage` (needs `useState`), `TracesPage`, and `ForecastChart` (recharts needs the DOM).

## Pages

| Route | Purpose |
|---|---|
| `/` | Grid of every supported ticker with its latest forecast |
| `/forecast/[ticker]` | Detail page — chart, analogues, reasoning |
| `/reports` | List of S3-stored intelligence briefs |
| `/backtest` | Interactive form → runs a backtest → shows Sharpe/drawdown/etc. |
| `/traces` | Embed a Langfuse trace by ID |

## Local development

```bash
# 1. Install deps
cd frontend
npm install

# 2. Set the api_gateway URL.
cp .env.example .env.local
# edit .env.local  →  NEXT_PUBLIC_API_BASE_URL=http://localhost:8007

# 3. Start the dev server (hot reload, fast refresh).
npm run dev

# Visit http://localhost:3000.
```

If the api_gateway isn't running, the home page falls back to **mock data** with a visible "mock" banner. The dashboard is meaningful even without a backend.

## Production build

```bash
npm run build       # creates .next/ (production-optimized)
npm run start       # serves .next/ on port 3000
```

A successful build prints a table of routes with first-load JS sizes — keep these under ~200 KB per page.

## Deploy to Vercel

1. Push `main` to GitHub (already done in earlier phases).
2. Go to https://vercel.com/new and import the `AyushTripathi1010/MarketPulse` repo.
3. **Important**: set the project's "Root Directory" to `frontend`. Vercel will then auto-detect Next.js.
4. Set environment variables:
   - `NEXT_PUBLIC_API_BASE_URL` → the production api_gateway URL (e.g. `https://abc123.execute-api.us-east-1.amazonaws.com`)
   - `NEXT_PUBLIC_LANGFUSE_PUBLIC_URL` → your self-hosted Langfuse public URL (optional)
5. Click "Deploy". Vercel runs `npm run build`, ships, and gives you a `https://marketplus-yourname.vercel.app` URL.

Future pushes to `main` auto-deploy. Pull requests get preview URLs.

## Folder layout

```
frontend/
├── app/                          # App Router pages (route = folder)
│   ├── layout.tsx                # root layout with <Nav>
│   ├── page.tsx                  # home (Server Component)
│   ├── forecast/[ticker]/page.tsx
│   ├── reports/page.tsx
│   ├── backtest/page.tsx         # Client Component (uses useState)
│   ├── traces/page.tsx           # Client Component (interactive)
│   └── globals.css               # Tailwind imports
├── components/                   # reusable presentation pieces
│   ├── Nav.tsx
│   ├── ForecastCard.tsx
│   ├── ForecastChart.tsx         # recharts (client)
│   ├── RegimeBadge.tsx
│   └── ConfidenceBadge.tsx
└── lib/
    ├── api.ts                    # typed fetch client + mock fallback
    ├── types.ts                  # mirrors shared Pydantic models
    └── tickers.ts                # SUPPORTED_TICKERS
```

## What this frontend does NOT do (yet)

- **Authentication**: anyone with the URL can hit the dashboard. Fine
  for a portfolio demo; real prod would add NextAuth + IAM or basic
  auth at the edge.
- **WebSocket / live updates**: the dashboard refreshes on page load.
  Phase 9 may add SSE or polling for live tile updates.
- **Charts of historical prices**: ForecastChart shows the predicted
  band only. Adding a /price-history endpoint to api_gateway + a
  historical line series is a Phase 9+ extension.
- **Light mode**: dark-by-default. Light mode would mostly be a
  Tailwind theme swap.
