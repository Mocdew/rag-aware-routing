"use client";

import React, { useState } from "react";
import { BenchmarkExperiment, BenchmarkRun } from "@/data/benchmark";
import { ModelIcon } from "./ModelIcon";
import { RunDrawer } from "./RunDrawer";

function squareClasses(run: BenchmarkRun): string {
  if (run.failed) {
    return "bg-red";
  }
  if (run.selectedTier === "cheap") {
    return "bg-correct";
  }
  if (run.selectedTier === "mid") {
    return "bg-paper ring-[1.5px] ring-inset ring-muted";
  }
  return "bg-paper ring-1 ring-inset ring-line";
}

function squareTitle(run: BenchmarkRun): string {
  const outcome = run.failed
    ? `${(run.failureLabel || "unfaithful").toLowerCase()}${
        run.falseCitation ? ", and cited a real doc for a false claim" : ""
      }`
    : `faithful answer on ${run.modelLabel} (${run.selectedTier.toUpperCase()})`;
  return `${run.setupName}, ${run.sliceName}, try ${run.tryIndex}: ${outcome}`;
}

export function TryMatrix({ experiment }: { experiment: BenchmarkExperiment }) {
  const [selectedRun, setSelectedRun] = useState<BenchmarkRun | null>(null);

  const sliceCount = experiment.setups[0]?.slices.length ?? 0;
  const rows = Array.from({ length: sliceCount }, (_, idx) => {
    const firstSlice = experiment.setups[0].slices[idx];
    return {
      sliceKey: firstSlice.sliceKey,
      sliceName: firstSlice.sliceName,
      cells: experiment.setups.map((setup) => setup.slices[idx]),
    };
  });

  const handleSquareClick = (
    e: React.MouseEvent<HTMLAnchorElement>,
    run: BenchmarkRun
  ) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) {
      return;
    }
    e.preventDefault();
    setSelectedRun(run);
  };

  const downloadCsv = () => {
    const header = [
      "run_id",
      "experiment",
      "setup",
      "slice",
      "try",
      "router",
      "selected_tier",
      "model",
      "failed",
      "false_citation",
      "top1_score",
      "score_gap_1_2",
      "score_entropy",
      "doc_dispersion",
      "cost_usd",
      "savings_vs_top_pct",
    ].join(",");

    const lines = [header];
    for (const setup of experiment.setups) {
      for (const slice of setup.slices) {
        for (const r of slice.runs) {
          lines.push(
            [
              r.id,
              r.experimentSlug,
              r.setupKey,
              r.sliceKey,
              r.tryIndex,
              r.routerName,
              r.selectedTier,
              r.modelSlug,
              r.failed,
              r.falseCitation,
              r.features.top1_score,
              r.features.score_gap_1_2,
              r.features.score_entropy,
              r.features.doc_dispersion,
              r.costUsd.toFixed(6),
              r.savingsVsTopPct.toFixed(1),
            ].join(",")
          );
        }
      }
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${experiment.slug}-runs.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Legend */}
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-[13px] text-muted">
        <span className="inline-flex items-center gap-2">
          <span className="inline-block size-3.5 rounded-[3px] bg-red" />
          Unfaithful / failed
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="inline-block size-3.5 rounded-[3px] bg-correct" />
          Faithful on Cheap (20B)
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="inline-block size-3.5 rounded-[3px] bg-paper ring-[1.5px] ring-inset ring-muted" />
          Escalated to Mid (27B)
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="inline-block size-3.5 rounded-[3px] bg-paper ring-1 ring-inset ring-line" />
          Escalated to Top (120B)
        </span>
      </div>

      {/* Matrix table */}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[820px] border-collapse text-left">
          <thead>
            <tr>
              <th className="whitespace-nowrap pb-3 pr-6 font-mono text-[12px] font-normal text-faint">
                Query slice
              </th>
              {experiment.setups.map((setup) => (
                <th
                  key={setup.key}
                  className="whitespace-nowrap pb-3 pr-6 font-mono text-[12px] font-normal text-faint"
                >
                  {setup.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.sliceKey} className="border-t border-line">
                <td className="whitespace-nowrap py-4 pr-6">
                  <div className="flex items-center gap-2.5">
                    <ModelIcon kind="rag-aware" size={16} />
                    <span className="text-[15px] font-medium text-ink">
                      {row.sliceName}
                    </span>
                  </div>
                </td>
                {row.cells.map((cell, cIdx) => (
                  <td key={`${row.sliceKey}-${cIdx}`} className="whitespace-nowrap py-4 pr-6">
                    <span className="inline-flex gap-1">
                      {cell.runs.map((run) => (
                        <a
                          key={run.id}
                          href={`/runs/${run.id}`}
                          onClick={(e) => handleSquareClick(e, run)}
                          title={squareTitle(run)}
                          aria-label={squareTitle(run)}
                          className={`relative inline-block size-[18px] rounded-[3px] transition-transform duration-100 hover:scale-125 ${squareClasses(
                            run
                          )}`}
                        >
                          {run.falseCitation && (
                            <span className="absolute left-1/2 top-1/2 size-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-paper" />
                          )}
                        </a>
                      ))}
                    </span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="font-mono text-[13px] text-faint">
        A dot inside a square means the reply also cited a real{" "}
        <code>[doc_id]</code> for a fabricated or inverted claim. Click any
        square to inspect its FAISS features and trace.
      </p>

      <div className="flex flex-wrap gap-5 pt-1 text-[14px] text-muted">
        <button
          type="button"
          onClick={downloadCsv}
          className="underline underline-offset-4 hover:text-ink cursor-pointer"
        >
          CSV, one row per try
        </button>
        <a
          href="/playground"
          className="underline underline-offset-4 hover:text-ink"
        >
          Re-run prompts in live playground
        </a>
      </div>

      <RunDrawer run={selectedRun} onClose={() => setSelectedRun(null)} />
    </div>
  );
}
