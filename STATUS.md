# MarketPulse — Live Status

_Last updated: 2026-12-28_
_Current focus: Forecast-quality meta-predictor pipeline shipped locally. Awaiting user sync-points UA/UB/UC to train the actual XGBoost artifact. Original Batches E–H (live-stack verification) remain blocked on user API-key provisioning._

## TL;DR

Phases 0–9 code-complete and committed. Phase 4 pivoted TWICE: from Phi-3 direction classifier (33% chance) → Phi-3 vol-regime classifier (35% chance, no learnable signal at this horizon) → **XGBoost forecast-quality meta-predictor** (target: 70%+ via coverage prediction with 16 features, time-based split, early stopping, over/underfit diagnostics). The meta-predictor code is wired and stub-safe; CI stays green with or without a trained artifact. Phase 9 CI confirmed green on GitHub.

## Phase status

| Phase | What it does | Code | Tests | Verified live | Notes |
|---|---|---|---|---|---|
| 0 Foundation | monorepo + docker skeleton | ✅ | ✅ | ⬜ | `make up` + `make health` not re-verified this session |
| 1 Data layer | yFinance + Alpaca → Parquet | ✅ | ✅ | ⬜ | needs real `ALPACA_API_KEY` to verify live |
| 2 Forecast | TFT inference + training | ✅ | ✅ | ⬜ | training scripts shipped (Q2); awaiting UA (Colab T4 TFT training) |
| 3 Orchestrator | LangGraph + Langfuse | ✅ | ✅ | ⬜ | traces need local Langfuse |
| 4 Critic ML | Forecast-quality meta-predictor | ✅ | ✅ | ⬜ | pivoted from Phi-3 (both direction and vol attempts ≈ chance) to XGBoost coverage predictor. Stub-safe wiring in `/critique`. Awaits UC artifact. |
| 5 Hybrid RAG | Qdrant + BM25 + rerank | ✅ | ✅ | ⬜ | auto-seeds from `SEED_CORPUS` on critic startup |
| 6 Backtest | walk-forward + Sharpe + drawdown | ✅ | ✅ | ⬜ | runs on fixture data in tests |
| 7 Lambda | handler + SAM template | ✅ | ✅ | — | out of scope for local-complete |
| 8 Frontend | Next.js 15 dashboard | ✅ | ✅ | ⬜ | committed; builds clean |
| 9 CI/CD | GitHub Actions lint + test | ✅ | ✅ | — | **green on GitHub** (Phase 9 confirmed) |
| 10 Polish | ADRs + interview doc | 🔴 | — | — | optional post-core |

Legend: ✅ done · 🟡 partial · 🔴 not started · ⬜ pending · — N/A

## What works right now

- `uv sync --all-packages` → clean install (xgboost 3.5.0 added to critic)
- `uv run pytest -q` → **250 passed** (ruff fingerprint guard + context provider + analogue hit-rate + fingerprint guard + `/critique-only` + `/reports/body` + TFT attention-weight extraction, all covered)
- `cd frontend && npm run build` → compiled successfully; `npm run type-check` + `npm run lint` clean; standalone bundle produced for the Docker image
- `cd frontend && docker build -f Dockerfile .` → ~130 MB prod image; standalone Next.js bundle
- `uv run ruff check services/ scripts/ shared/` → clean (broadened from the api_gateway-only narrow scope — all Phase 0-7 lint debt swept)
- `uv run python scripts/fetch_ohlcv_backfill.py` → 5 ticker parquet files + VIX (already on disk)
- GitHub Actions CI → python job runs ruff over full tree + full pytest; frontend job runs lint + type-check + build
- `/critique` endpoint:
    - When no model artifact: returns `confidence="MEDIUM"` via grader stub (graceful degradation).
    - When artifact present: builds real `MarketContext` from parquet, computes real `analogue_hit_rate` from retrieved analogues, verifies feature fingerprint, returns `HIGH|MEDIUM|LOW` based on calibrated thresholds.
- `/critique-only` on orchestrator (new) — the gateway's composite path that was previously 404ing silently; now returns a real Critique (or a degraded UNKNOWN on critic failure).
- `/reports/body` on api_gateway (new) — fetches markdown body for one brief; frontend Reports page now expands rows inline.
- TFT variable importance threaded into `Forecast.attention_weights` via `interpret_output` — the two attn_* features in the XGBoost grader now carry real signal instead of being permanently zero.
- `last_close` threaded end-to-end forecast → gateway → orchestrator → critic — the grader's `point_vs_last_price_rel` feature now carries a real value instead of NaN.
- Notebook 04 end-to-end validated on synthetic 3800-row fixture (training→serving round-trip; fingerprint-mismatch refuse-to-load guard also verified).
- `docker-compose up` now brings the full stack including frontend on port 3000.

## What's pending

### Artifacts (blocked on user sync-points UA/UB/UC)
- `models/tft_meta_v1.ckpt` — unblocked-by: **user runs `scripts/train_tft_for_meta.py` on Colab T4** (~30 min)
- `data/tft_forecasts.parquet` — unblocked-by: UA complete + user runs `scripts/generate_tft_forecasts.py` locally (~15 min)
- `models/forecast_quality_xgb_v1.pkl` + `models/forecast_quality_thresholds.json` — unblocked-by: UB complete + user runs `notebooks/04_forecast_quality_meta.ipynb` (~5 min)

### Config (blocked on user)
- `.env` not populated (unblocked-by: user provisions Alpaca, Groq, HF, optional AWS/DagsHub/Langfuse keys)
- `HF_VOL_REGIME_MODEL_ID` not set — the v2 vol-regime Phi-3 is deprecated by the Phase 4 pivot anyway; critic stub-grades without it

### Live-stack verification (blocked on `.env`)
- Original completion-plan Batches E–H (check-env, docker up, orchestrator curl, frontend dev-server) all require `.env` filled. Scripts and services are shipped; execution waits on user.

### Phase 10 polish (optional)
- 4 Architecture Decision Records (`docs/adr/`)
- `learning/22-interview-qa.md` — first-person difficulty stories
- Demo Loom recording
- Re-tag Phase 5 RAG seed corpus with volatility labels (or drop the Phi-3 code entirely post-pivot)
- ~~Ruff backfill for Phase 0-7 code~~ — done 2026-12-29
- Full MD rendering on report bodies via react-markdown + rehype-sanitize (today's version uses a `<pre>` for safety)

## Known issues / risks

- **~~Ruff narrowed to services/api_gateway~~** — cleared 2026-12-29; full `services/ scripts/ shared/` tree now lint-clean. CI broadened accordingly.
- **Phi-3 v1 direction classifier was chance-level (33%)** — causes: wrong LoRA target_modules for Phi-3 fused layers, no completion-only loss masking, weak direction-prediction signal at 20d. Fixed and re-attempted as v2 vol-regime; also chance (35%). Both documented as ablations. Pivoted to forecast-quality meta-predictor.
- **Phase 5 RAG seed-corpus vocabulary mismatch** (legacy, from Phi-3 v2 pivot) — seed corpus tagged with directional regimes; vol-regime classifier emits different labels. Deferred to Phase 10. Not exercised post-forecast-quality pivot.
- **~~`_NEUTRAL_MARKET_CONTEXT`~~** — removed 2026-12-29; replaced with `ParquetMarketContextProvider` (real data) with Stub fallback only when parquet is missing. The old constants live on in `StubMarketContextProvider.get()` as the explicit degradation path.
- **Daily Colab T4 quota** (~12 GPU-hours) — Phase 4 v3 TFT training uses one-shot ~30 min training (not rolling monthly) to stay well inside quota.
- **Report body rendering uses `<pre>` not Markdown components** — safe-by-default (no HTML injection) but less visually polished than react-markdown would give. Phase 10 upgrade.

## How to reproduce the current state

```bash
git clone https://github.com/AyushTripathi1010/MarketPulse.git && cd MarketPulse
uv sync --all-packages
uv run pytest -q                              # expect 215 passed
cd frontend && npm install && npm run build   # expect compiled successfully

# For the forecast-quality training pipeline (needs Colab + local CPU):
# 1. Colab (~30 min, needs T4 GPU):
#    scripts/fetch_ohlcv_backfill.py   → data/ohlcv/*.parquet + data/vix.parquet
#    scripts/train_tft_for_meta.py     → models/tft_meta_v1.ckpt
# 2. Local CPU (~15 min):
#    scripts/generate_tft_forecasts.py → data/tft_forecasts.parquet
# 3. Local CPU (~5 min):
#    notebooks/04_forecast_quality_meta.ipynb → models/forecast_quality_xgb_v1.pkl

# For the full live stack (needs .env with real keys):
docker compose up -d && make health
curl -X POST http://localhost:8003/critique -d '{"forecast":{...},"recent_news":[]}'
```

## Change log

- 2026-12-09: `STATUS.md` created; completion plan opened
- 2026-12-09: Added `docs/runbook-finetune.md` (local); `pdf-inspection/` gitignored
- 2026-12-09: Phase 8 committed (Next.js 15 dashboard + api_gateway routes); 199 pytest
- 2026-12-09: Phase 9 CI workflow written (python + frontend jobs)
- 2026-12-26: Phase 4 pivot v2 — vol-regime target, fixed LoRA/loss-mask/split in notebook 03. 205 pytest.
- 2026-12-28: Phase 9 CI green on GitHub (both jobs ✅)
- 2026-12-28: Phase 4 pivot **v3** — abandoned Phi-3 fine-tune (both attempts chance-level); redesigned as XGBoost forecast-quality meta-predictor. New spec at `docs/superpowers/specs/2026-12-28-critic-forecast-quality-meta-design.md`
- 2026-12-28: Batch Q1 — xgboost dep + `critic/quality/` skeleton + MarketContext schema
- 2026-12-28: Batch Q2 — three data-pipeline scripts (backfill + TFT train + walk-forward inference)
- 2026-12-28: Batch Q3 — `features.py` (16 features, pure functions) + `forecast_quality.py` (stub-safe XGBoost grader) + 9 regression tests
- 2026-12-28: Batch Q4 — `notebooks/04_forecast_quality_meta.ipynb` (18 cells, all 6 overfit/underfit diagnostics)
- 2026-12-28: Batch Q5 — `/critique` endpoint routes confidence through grader (stub-safe); 215 pytest
- 2026-12-28: Awaiting user sync-points UA (Colab TFT training) → UB (walk-forward inference) → UC (XGBoost notebook run) to produce the model artifact
- 2026-12-29: **Frontend + backend finishing pass** (pre-UC, user runs the notebook manually):
    - Full TFT variable-importance extraction wired into `Forecast.attention_weights` (was `{}`); unlocks the `attn_top_feature_weight` + `attn_sentiment_share` features for the grader.
    - `last_close` propagated end-to-end on the `Forecast` schema: forecast service → api_gateway → orchestrator `/critique-only` → critic grader. The grader's `point_vs_last_price_rel` now carries a real value.
    - `/critique-only` endpoint on orchestrator (previously the api_gateway called it and always got 404).
    - `/reports/body` endpoint on api_gateway + `ReportRow` client component on frontend — the Reports page rows now expand to show the markdown brief inline.
    - Frontend ESLint flat config + CI step (lint was prompting interactively before).
    - Frontend production Dockerfile (multi-stage, standalone bundle, non-root user) + `frontend` service wired into docker-compose on port 3000.
    - Full ruff cleanup across `services/ scripts/ shared/` — 49 I001 + 11 F401 + 3 misc errors fixed; CI ruff scope broadened from `services/api_gateway` to the full tree.
    - **250 pytest green** (was 244). Added tests: `/critique-only` happy/omit/degrade, `/reports/body` bad-key/stub/S3-fetch, TFT attention assertions in training smoke.
- 2026-12-28: **Pre-UC polish pass** — replaced hard-coded `_NEUTRAL_MARKET_CONTEXT` + `0.5` analogue-hit-rate placeholder with real providers. This is what raises expected accuracy from "stub-safe-only" to "genuinely learning from the TFT's structured miscalibration":
    - `critic.quality.context` — `ParquetMarketContextProvider` reads VIX + OHLCV + optional tft_forecasts; `StubMarketContextProvider` + `build_provider` factory for graceful degradation when data missing.
    - `critic.quality.analogues.compute_analogue_hit_rate` — honest directional-agreement computation; NaN when undefined so XGBoost's native missing-value handling applies (not a hardcoded 0.5).
    - `features.is_month_end` — fixed to use actual last-3-business-days (was coarse `t.day >= 26` proxy that fired on non-trading days).
    - `CritiqueRequest.last_close: float | None` added + NaN sentinel in grader when caller omits.
    - `forecast_quality_feature_fingerprint.json` written by notebook 04 + verified at grader load time — stale model with drifted `FEATURE_ORDER` is refused (falls back to stub) rather than silently serving a mis-ordered feature vector.
    - **Notebook 04 rewritten** to import `build_feature_vector` + `ParquetMarketContextProvider` + `compute_analogue_hit_rate` directly from the critic service — training-serving parity guaranteed by construction, not by remembering to keep two implementations in sync. NaN rather than 0 / 0.5 for unobservable RAG features at train time so the model learns the same "missing" branch it will hit at serve time.
    - Frontend `RegimeLabel` TS union + `RegimeBadge` CLASSES extended for `vol_low|vol_med|vol_high`.
    - Notebook validated end-to-end on synthetic 3800-row fixture: runs clean, writes artifacts, critic loads + grades with the artifact (training→serving round-trip verified). Fingerprint-mismatch guard also verified against real artifact.
    - **244 pytest green** (was 215 — added 29 tests covering the new provider, analogue hit-rate, is_month_end, NaN handling, and fingerprint guard). Frontend type-check clean.
