"use client";

import { usePathname } from "next/navigation";

export function SampleDataNotice() {
  // The playground shows real gateway output, not the sample benchmark data.
  if (usePathname().startsWith("/playground")) return null;
  return (
    <p
      role="note"
      className="rounded-lg bg-wash px-4 py-3 text-[14px] leading-relaxed text-muted"
    >
      <strong className="font-semibold text-ink">Illustrative data.</strong> The
      benchmark hasn&apos;t been run yet. Pass rates, costs, latencies and model
      replies shown here are hand-written examples, not measured results.
    </p>
  );
}
