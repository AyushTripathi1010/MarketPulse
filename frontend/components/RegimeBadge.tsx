/**
 * Color-coded regime indicator: bull (green) / bear (red) / sideways (amber).
 *
 * Pure presentation component — no state, no fetching. Reusable on every
 * page that shows a regime label.
 */
import type { RegimeLabel } from "@/lib/types";

const CLASSES: Record<RegimeLabel, string> = {
  bull: "bg-positive/15 text-positive ring-positive/40",
  bear: "bg-negative/15 text-negative ring-negative/40",
  sideways: "bg-caution/15 text-caution ring-caution/40",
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
