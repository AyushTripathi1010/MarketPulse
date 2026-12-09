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
  // No `output: "standalone"` for now — Vercel handles its own bundling.
  // If we ever self-host, switching to "standalone" gives a portable build.
};

export default nextConfig;
