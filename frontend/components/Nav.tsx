/**
 * Top navigation bar.
 *
 * Client Component (no "use client" needed because we don't use hooks)
 * but kept simple on purpose — the App Router's <Link> handles
 * client-side navigation without a full page reload.
 */
import Link from "next/link";

const LINKS: ReadonlyArray<{ href: string; label: string }> = [
  { href: "/", label: "Home" },
  { href: "/reports", label: "Reports" },
  { href: "/backtest", label: "Backtest" },
  { href: "/traces", label: "Traces" },
];

export default function Nav() {
  return (
    <nav className="border-b border-ink-600 bg-ink-800/80 backdrop-blur">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
        <Link
          href="/"
          className="flex items-center gap-2 text-lg font-semibold text-white"
        >
          <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-positive" />
          MarketPulse
        </Link>
        <ul className="flex gap-6 text-sm text-slate-300">
          {LINKS.map((l) => (
            <li key={l.href}>
              <Link
                href={l.href}
                className="transition hover:text-white"
              >
                {l.label}
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </nav>
  );
}
