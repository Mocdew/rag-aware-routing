import React from "react";

export type TierOrRouterIconKey =
  | "cheap"
  | "mid"
  | "top"
  | "rag-aware"
  | "query-only"
  | "cascade";

export function ModelIcon({
  kind,
  size = 16,
  className = "",
}: {
  kind: TierOrRouterIconKey;
  size?: number;
  className?: string;
}) {
  const s = size;

  if (kind === "cheap") {
    // Minimal 1-ring / spark mark for gpt-oss-20b (Cheap tier)
    return (
      <svg
        width={s}
        height={s}
        viewBox="0 0 16 16"
        fill="none"
        className={`shrink-0 text-muted ${className}`}
        aria-hidden="true"
      >
        <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.4" />
        <circle cx="8" cy="8" r="1.8" fill="currentColor" />
      </svg>
    );
  }

  if (kind === "mid") {
    // Geometric diamond lattice mark for Qwen 3.8 27B (Mid tier)
    return (
      <svg
        width={s}
        height={s}
        viewBox="0 0 16 16"
        fill="none"
        className={`shrink-0 text-muted ${className}`}
        aria-hidden="true"
      >
        <rect
          x="8"
          y="2"
          width="8.48"
          height="8.48"
          rx="1.4"
          transform="rotate(45 8 2)"
          stroke="currentColor"
          strokeWidth="1.4"
        />
        <rect
          x="8"
          y="5.2"
          width="3.96"
          height="3.96"
          transform="rotate(45 8 5.2)"
          fill="currentColor"
        />
      </svg>
    );
  }

  if (kind === "top") {
    // Concentric multi-spoke mark for gpt-oss-120b (Top tier)
    return (
      <svg
        width={s}
        height={s}
        viewBox="0 0 16 16"
        fill="none"
        className={`shrink-0 text-ink ${className}`}
        aria-hidden="true"
      >
        <circle cx="8" cy="8" r="6" stroke="currentColor" strokeWidth="1.4" />
        <path
          d="M8 2.5v11M2.5 8h11M4.2 4.2l7.6 7.6M11.8 4.2l-7.6 7.6"
          stroke="currentColor"
          strokeWidth="1.15"
        />
      </svg>
    );
  }

  if (kind === "query-only") {
    return (
      <svg
        width={s}
        height={s}
        viewBox="0 0 16 16"
        fill="none"
        className={`shrink-0 text-muted ${className}`}
        aria-hidden="true"
      >
        <path
          d="M2.5 5h11M2.5 8h7.5M2.5 11h5"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
      </svg>
    );
  }

  if (kind === "cascade") {
    return (
      <svg
        width={s}
        height={s}
        viewBox="0 0 16 16"
        fill="none"
        className={`shrink-0 text-ink ${className}`}
        aria-hidden="true"
      >
        <path
          d="M2.5 12h3.5V8h3.5V4h4"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    );
  }

  // Default: rag-aware router fork mark
  return (
    <svg
      width={s}
      height={s}
      viewBox="0 0 16 16"
      fill="none"
      className={`shrink-0 text-ink ${className}`}
      aria-hidden="true"
    >
      <path
        d="M2.5 8h4l3-4.5h4M6.5 8l3 4.5h4"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
