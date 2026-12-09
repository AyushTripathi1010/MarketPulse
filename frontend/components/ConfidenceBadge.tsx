/**
 * HIGH / MEDIUM / LOW / UNKNOWN confidence pill.
 *
 * Separate from RegimeBadge because the two answer different questions:
 *  - RegimeBadge: which way is the market trending?
 *  - ConfidenceBadge: how much should I trust THIS forecast?
 */
import type { Confidence } from "@/lib/types";

const CLASSES: Record<Confidence, string> = {
  HIGH: "bg-positive/15 text-positive ring-positive/40",
  MEDIUM: "bg-caution/15 text-caution ring-caution/40",
  LOW: "bg-negative/15 text-negative ring-negative/40",
  UNKNOWN: "bg-slate-500/15 text-slate-400 ring-slate-500/40",
};

export default function ConfidenceBadge({ value }: { value: Confidence }) {
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ring-1 ${CLASSES[value]}`}
    >
      {value}
    </span>
  );
}
