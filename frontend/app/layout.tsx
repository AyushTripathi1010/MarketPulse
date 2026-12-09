/**
 * Root layout.
 *
 * App Router layouts wrap every page below them. The root layout MUST
 * render <html> and <body> — Next.js doesn't insert them otherwise.
 * Anything we put here (nav, footer, providers) is shared across all
 * pages without re-rendering between navigations.
 */
import type { Metadata } from "next";
import "./globals.css";
import Nav from "@/components/Nav";

export const metadata: Metadata = {
  title: "MarketPulse — Self-evolving market intelligence",
  description:
    "Live stock & crypto forecasts with LLM-graded confidence, hybrid-RAG-retrieved analogues, and walk-forward backtests.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="font-sans antialiased">
        <Nav />
        <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
          {children}
        </main>
      </body>
    </html>
  );
}
