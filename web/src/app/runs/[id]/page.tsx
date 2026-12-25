import Link from "next/link";
import { notFound } from "next/navigation";
import { ModelIcon } from "@/components/ModelIcon";
import { RunTraceView } from "@/components/RunTraceView";
import { getAllRuns, getExperimentBySlug, getRunById } from "@/data/benchmark";

export function generateStaticParams() {
  return getAllRuns().map((r) => ({ id: r.id }));
}

export default async function RunDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const run = getRunById(id);
  if (!run) {
    notFound();
  }

  const exp = getExperimentBySlug(run.experimentSlug);

  return (
    <div className="pt-10 sm:pt-14 max-w-3xl">
      <p className="font-mono text-[13px] text-faint">
        <Link
          href={`/experiments/${run.experimentSlug}`}
          className="underline underline-offset-4 hover:text-ink"
        >
          ← Experiment {run.experimentNumber}
          {exp ? `: ${exp.title}` : ""}
        </Link>
      </p>

      <div className="mt-4 flex items-center gap-3">
        <ModelIcon kind={run.selectedTier} size={20} />
        <h1 className="text-[26px] font-semibold leading-tight text-ink sm:text-[32px]">
          {run.setupName}, {run.sliceName}, try {run.tryIndex}
        </h1>
      </div>

      <dl className="mt-6 grid gap-y-2 border-t border-b border-line py-4 text-[14px] sm:grid-cols-[9rem_minmax(0,1fr)]">
        <dt className="font-mono text-[13px] text-faint">Outcome</dt>
        <dd className={run.failed ? "font-medium text-red" : "text-ink"}>
          {run.failed
            ? `Failed (${run.failureLabel || "Unfaithful"})${
                run.falseCitation ? " · cited a real [doc_id] falsely" : ""
              }`
            : "Faithful to retrieved NexusCloud corpus"}
        </dd>

        <dt className="font-mono text-[13px] text-faint">Router & Tier</dt>
        <dd className="font-mono text-[13.5px] text-ink">
          {run.routerName} → {run.selectedTier.toUpperCase()} ({run.modelSlug})
        </dd>

        <dt className="font-mono text-[13px] text-faint">Reference Cost</dt>
        <dd className="font-mono text-[13.5px] text-muted">
          ${run.costUsd.toFixed(6)} vs ${run.alwaysTopCostUsd.toFixed(6)} Always-Top (
          {run.savingsVsTopPct.toFixed(1)}% saved)
        </dd>
      </dl>

      <div className="mt-8">
        <RunTraceView run={run} />
      </div>
    </div>
  );
}
