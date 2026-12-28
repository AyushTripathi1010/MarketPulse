/**
 * Color-coded regime indicator.
 *
 * Direction regimes (v1): bull (green) / bear (red) / sideways (amber).
 * Vol regimes (v2):      vol_low (green) / vol_med (amber) / vol_high (red).
 *
 * Pure presentation component — no state, no fetching. Reusable on every
 * page that shows a regime label.
 */
import type { RegimeLabel } from "@/lib/types";

const CLASSES: Record<RegimeLabel, string> = {
  // Direction regimes (legacy, Phi-3 v1).
  bull: "bg-positive/15 text-positive ring-positive/40",
  bear: "bg-negative/15 text-negative ring-negative/40",
  sideways: "bg-caution/15 text-caution ring-caution/40",
  // Vol regimes (Phi-3 v2). Low vol = calm (green); high vol = turbulent (red).
  vol_low: "bg-positive/15 text-positive ring-positive/40",
  vol_med: "bg-caution/15 text-caution ring-caution/40",
  vol_high: "bg-negative/15 text-negative ring-negative/40",
};

export default function RegimeBadge({
  label,
  confidence,
}: {
  label: RegimeLabel;
  confidence?: number;
}) {
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-semibold uppercase ring-1 ${CLASSES[label]}`}
    >
      {label}
      {typeof confidence === "number" && (
        <span className="opacity-70">
          {(confidence * 100).toFixed(0)}%
        </span>
      )}
    </span>
  );
}
