/**
 * next.config.ts — Next.js configuration for MarketPulse dashboard.
 *
 * Key choices:
 *  - reactStrictMode: enables React's double-rendering in dev to surface
 *    bugs around side-effects in components. Standard for new projects.
 *  - poweredByHeader: false. Removes the X-Powered-By header. Tiny security
 *    hardening + ~14 bytes saved per response.
 *  - env: surfaces NEXT_PUBLIC_API_BASE_URL to the client. We use
 *    NEXT_PUBLIC_ prefix because Next.js inlines those into the browser
 *    bundle at build time. Server-only secrets (DB URLs, API keys we
 *    don't want exposed) WOULDN'T have that prefix.
 */
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  // "standalone" emits a self-contained server bundle at
  // .next/standalone/server.js that the Dockerfile copies. On Vercel the
  // flag is a no-op — Vercel does its own bundling — so it's safe to
  // leave on both for self-hosted docker-compose and for Vercel deploys.
  output: "standalone",
};

export default nextConfig;
