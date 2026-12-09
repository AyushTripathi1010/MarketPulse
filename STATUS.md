# MarketPulse — Live Status

_Last updated: 2026-12-09_
_Current focus: Part D — push CI and watch for green_

## TL;DR

Phases 0–7 of the master plan are committed and tested. Phase 8 (Next.js dashboard + api_gateway routes) is on disk but uncommitted. Phase 9 (CI/CD) not started. No models trained; no live end-to-end run yet. Completion plan is at `docs/superpowers/plans/2026-12-09-marketplus-completion.md`.

## Phase status

| Phase | What it does | Code | Tests | Verified live | Notes |
|---|---|---|---|---|---|
| 0 Foundation | monorepo + docker skeleton | ✅ | ✅ | ⬜ | `make up` + `make health` not yet re-verified this session |
| 1 Data layer | yFinance + Alpaca → Parquet | ✅ | ✅ | ⬜ | needs real `ALPACA_API_KEY` to verify live |
| 2 Forecast | TFT inference + training | ✅ | ✅ | ⬜ | no trained checkpoint yet |
| 3 Orchestrator | LangGraph + Langfuse | ✅ | ✅ | ⬜ | traces need local Langfuse |
| 4 Phi-3 critic | QLoRA adapter + regime classify | ✅ | ✅ | ⬜ | Colab fine-tune pending |
| 5 Hybrid RAG | Qdrant + BM25 + rerank | ✅ | ✅ | ⬜ | auto-seeds from `SEED_CORPUS` on critic startup |
| 6 Backtest | walk-forward + Sharpe + drawdown | ✅ | ✅ | ⬜ | runs on fixture data in tests |
| 7 Lambda | handler + SAM template | ✅ | ✅ | — | out of scope for local-complete |
| 8 Frontend | Next.js 15 dashboard | ✅ | ✅ | ⬜ | committed; frontend build + type-check green |
| 9 CI/CD | GitHub Actions lint + test | ✅ | ⬜ | — | ci.yml written; awaiting first push to verify green on GitHub |
| 10 Polish | ADRs + interview doc | 🔴 | — | — | optional post-core |

Legend: ✅ done · 🟡 partial/uncommitted · 🔴 not started · ⬜ pending · — N/A

## What works right now

- `uv sync --all-packages` → clean install
- `uv run pytest -q` → 199 passed in 53.20s
- `cd frontend && npm run build` → compiled successfully
- Individual service `/health` endpoints in Docker (last verified during Phase 0)

## What's pending

### Code
- Phase 9 CI not yet verified green on GitHub (unblocked-by: Batch D push)
- README still claims "199 tests passing" without CI proof (unblocked-by: Phase 9 green)

### Artifacts
- No trained TFT checkpoint on disk (unblocked-by: Batch F — training on real OHLCV)
- No Phi-3 regime adapter on HF Hub (unblocked-by: **user runs Colab notebook**, see `docs/runbook-finetune.md`)

### Config
- No `.env` file (unblocked-by: user provisions keys — see `.env.example`)
- `HF_REGIME_MODEL_ID` not set (unblocked-by: Colab run completing)

### Data
- Qdrant collection auto-seeds from built-in `SEED_CORPUS` on critic startup (no manual step unless live indexing of real news is wanted)

## Known issues / risks

- Ruff narrowed to `services/api_gateway` in `ci.yml` due to pre-existing import-sort (I001) lint debt in Phase 0-7 code (backtest, critic, data_ingest, forecast, orchestrator, report, shared). 66 fixable errors exist outside the gateway scope. Scheduled for Phase 10 polish.

## How to reproduce the current state

```bash
git clone https://github.com/AyushTripathi1010/MarketPulse.git && cd MarketPulse
uv sync --all-packages
uv run pytest -q
cd frontend && npm install && npm run build
# Live run requires .env + trained models — see Part D of the completion plan.
```

## Change log

- 2026-12-09: `STATUS.md` created; completion plan opened at `docs/superpowers/plans/2026-12-09-marketplus-completion.md`
- 2026-12-09: Added `docs/runbook-finetune.md` (local-only, docs/ gitignored); `pdf-inspection/` added to .gitignore
- 2026-12-09: Phase 8 committed (Next.js 15 dashboard + api_gateway routes); frontend builds clean; pytest 199 passing
- 2026-12-09: Phase 9 CI workflow written (python + frontend jobs); local dry-run green
