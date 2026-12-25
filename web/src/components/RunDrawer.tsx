"use client";

import Link from "next/link";
import React, { useEffect, useRef } from "react";
import { BenchmarkRun } from "@/data/benchmark";
import { ModelIcon } from "./ModelIcon";
import { RunTraceView } from "./RunTraceView";

export function RunDrawer({
  run,
  onClose,
}: {
  run: BenchmarkRun | null;
  onClose: () => void;
}) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (run) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [run]);

  const handleBackdropClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (e.target === dialog) {
      onClose();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      onClose={onClose}
      onClick={handleBackdropClick}
      className="run-drawer fixed inset-y-0 right-0 left-auto m-0 h-dvh max-h-dvh w-full max-w-[760px] overflow-y-auto border-l border-line bg-paper p-0 text-ink"
    >
      {run && (
        <div className="flex min-h-full flex-col">
          <div className="sticky top-0 z-10 flex items-start justify-between gap-4 border-b border-line bg-paper px-6 py-5 sm:px-8">
            <div className="flex items-center gap-2.5 min-w-0">
              <ModelIcon kind={run.selectedTier} size={18} />
              <h2 className="truncate text-[15px] sm:text-[16px] font-semibold text-ink">
                {run.setupName}, {run.sliceName}, try {run.tryIndex}:{" "}
                <span className={run.failed ? "text-red" : "text-muted font-normal"}>
                  {run.failed
                    ? `${(run.failureLabel || "unfaithful").toLowerCase()}${
                        run.falseCitation ? ", and cited a doc falsely" : ""
                      }`
                    : `faithful on ${run.modelLabel}`}
                </span>
              </h2>
            </div>

            <button
              type="button"
              onClick={onClose}
              className="shrink-0 rounded-md px-2.5 py-1 font-mono text-[13px] text-muted transition-colors hover:bg-wash hover:text-ink cursor-pointer"
            >
              Close
            </button>
          </div>

          <div className="flex-1 px-6 py-7 sm:px-8">
            <RunTraceView run={run} />

            {!run.id.startsWith("live-") && (
              <div className="mt-8 border-t border-line pt-5">
                <Link
                  href={`/runs/${run.id}`}
                  onClick={onClose}
                  className="text-[14px] text-muted underline underline-offset-4 hover:text-ink"
                >
                  Open as its own page, to share it
                </Link>
              </div>
            )}
          </div>
        </div>
      )}
    </dialog>
  );
}
