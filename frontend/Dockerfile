# syntax=docker/dockerfile:1.7
#
# MarketPulse frontend — Next.js 15 production image.
#
# Multi-stage build:
#   1. `deps`    — install npm deps (cached across source changes)
#   2. `builder` — produce the standalone .next build
#   3. `runner`  — minimal alpine image with just the compiled server
#
# Result is ~130 MB (vs 1.2 GB for a naive `COPY node_modules`), and start
# time is a few hundred ms because the standalone build is a flat tree.

# ---------------------------------------------------------------------------
# Stage 1 — install dependencies
# ---------------------------------------------------------------------------
FROM node:20-alpine AS deps
WORKDIR /app

# Only COPY the files `npm ci` reads. This keeps the layer cache stable
# across source edits — a .tsx change doesn't invalidate node_modules.
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts

# ---------------------------------------------------------------------------
# Stage 2 — build the standalone bundle
# ---------------------------------------------------------------------------
FROM node:20-alpine AS builder
WORKDIR /app

COPY --from=deps /app/node_modules ./node_modules
COPY . .

# Next.js 15 requires `output: "standalone"` in next.config.ts for this to
# produce .next/standalone/. See frontend/next.config.ts.
ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

# ---------------------------------------------------------------------------
# Stage 3 — runtime image (minimal)
# ---------------------------------------------------------------------------
FROM node:20-alpine AS runner
WORKDIR /app

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

# Non-root user — standard hardening. UID 1001 picked to avoid clashing
# with the alpine `node` user (UID 1000) that already exists.
RUN addgroup --system --gid 1001 nodejs && \
    adduser --system --uid 1001 nextjs

# Standalone bundle contains ONLY the server files that are actually imported
# at runtime — far smaller than `node_modules`. `public/` and `.next/static`
# are not in `standalone/` by design (CDN-friendly); we copy them explicitly.
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static
# public/ ships static assets (favicon, images). Empty today — kept with a
# .gitkeep so the layer always exists and the COPY never fails on a fresh
# clone before any asset is added.
COPY --from=builder --chown=nextjs:nodejs /app/public ./public

USER nextjs
EXPOSE 3000

# `server.js` is produced by Next.js inside standalone/. It reads PORT +
# HOSTNAME from env and starts the HTTP server directly — no need for
# `next start` (which depends on node_modules we didn't copy).
CMD ["node", "server.js"]
