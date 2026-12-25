import React from "react";
import { ExperimentSetup } from "@/data/benchmark";
import { ModelIcon } from "./ModelIcon";

export function SetupCardsGrid({ setups }: { setups: ExperimentSetup[] }) {
  return (
    <div className="grid gap-x-12 gap-y-10 md:grid-cols-2">
      {setups.map((setup) => {
        const hasFailures = setup.totalFailures > 0;
        return (
          <div key={setup.key}>
            {/* Unboxed border-b card header */}
            <div className="flex items-start justify-between gap-6 border-b border-line pb-3">
              <div className="space-y-1">
                <h3 className="text-[16px] font-semibold text-ink">
                  {setup.name}
                </h3>
                <p className="text-[14px] leading-relaxed text-muted">
                  {setup.description}
                </p>
                <p className="pt-0.5 font-mono text-[12px] text-faint">
                  ${setup.totalCostUsd.toFixed(4)} / {setup.totalTries} tries ·{" "}
                  {setup.savingsVsTopPct > 0.5
                    ? `${setup.savingsVsTopPct.toFixed(0)}% saved vs top`
                    : "0% saved (ceiling)"}
                </p>
              </div>

              <div className="shrink-0 text-right font-mono">
                <div
                  className={`text-[26px] leading-none ${
                    hasFailures ? "text-red" : "text-ink"
                  }`}
                >
                  {setup.totalFailures}
                </div>
                <div className="mt-1 text-[12px] text-faint">
                  of {setup.totalTries}
                </div>
              </div>
            </div>

            {/* Slice horizontal pill bars */}
            <ul className="mt-3 flex flex-col gap-2.5">
              {setup.slices.map((slice) => {
                const pct =
                  slice.total > 0 ? (slice.failures / slice.total) * 100 : 0;
                const rowHasFail = slice.failures > 0;
                return (
                  <li
                    key={slice.sliceKey}
                    className="grid grid-cols-[minmax(0,12rem)_minmax(0,1fr)_3.5rem] items-center gap-3"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <ModelIcon kind={slice.icon} size={16} />
                      <span className="truncate text-[14px] text-ink">
                        {slice.sliceName}
                      </span>
                    </div>

                    <div className="h-2 overflow-hidden rounded-full bg-track">
                      {pct > 0 && (
                        <div
                          className="h-full rounded-full bg-red"
                          style={{ width: `${pct}%` }}
                        />
                      )}
                    </div>

                    <span
                      className={`text-right font-mono text-[13px] ${
                        rowHasFail ? "text-red" : "text-faint"
                      }`}
                    >
                      {slice.failures}/{slice.total}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
        );
      })}
    </div>
  );
}
