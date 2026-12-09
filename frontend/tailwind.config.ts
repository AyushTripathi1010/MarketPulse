/**
 * Tailwind config — content paths cover the app router + components.
 *
 * theme.extend adds the MarketPulse color palette: a dark navy base
 * (#0a0e27) with accent emerald (positive) + amber (caution) + rose
 * (negative). Pure Tailwind default colors work fine but a 3-color
 * domain palette reads cleaner on a finance dashboard.
 */
import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Dark-mode-first palette. The dashboard is built dark; light mode
        // could be added later but most analyst tools are dark by default.
        ink: {
          900: "#0a0e27",   // page background
          800: "#111634",   // card background
          700: "#1b224b",   // raised card / hover
          600: "#2a325d",   // border
        },
        // Semantic colors for the financial domain.
        positive: "#10b981",   // emerald-500 — bull / wins
        negative: "#f43f5e",   // rose-500 — bear / losses
        caution: "#f59e0b",    // amber-500 — sideways / unknown
      },
      fontFamily: {
        // System stack — no web-font fetch, instant first paint.
        sans: [
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "sans-serif",
        ],
        mono: [
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "monospace",
        ],
      },
    },
  },
  plugins: [],
};

export default config;
