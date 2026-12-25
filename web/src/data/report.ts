import "server-only";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import type { ModelTierKey } from "./tiers";

export interface PolicyResult {
  policy: string;
  queries: number;
  pass_rate: number;
  pass_rate_ci: [number, number];
  avg_quality: number;
  total_cost_usd: number;
  cost_per_query_usd: number;
  savings_vs_top_pct: number;
  tier_share: Record<ModelTierKey, number>;
}

/** The fields this site shows from `BenchmarkReport` (src/rag_router/eval/report.py). */
export interface BenchmarkReport {
  dry_run: boolean;
  test_queries_labeled: number;
  test_queries_total: number;
  unsolved_by_any_tier: number;
  policies: PolicyResult[];
  by_source: Record<string, PolicyResult[]>;
  v3_vs_v2: {
    pass_rate_diff: number;
    pass_rate_ci: [number, number];
    cost_diff_pct: number;
    cost_diff_ci: [number, number];
  };
}

const REPORT_PATH = path.join(
  process.cwd(),
  "..",
  "data",
  "benchmark",
  "results",
  "report.json"
);

/**
 * The report written by `rag-router evaluate`, or null if there isn't one yet.
 * Every result on this site comes from this file. Simulated reports are refused.
 */
export function loadReport(): BenchmarkReport | null {
  if (!existsSync(REPORT_PATH)) return null;
  const report = JSON.parse(readFileSync(REPORT_PATH, "utf-8")) as BenchmarkReport;
  if (report.dry_run !== false) {
    throw new Error(`${REPORT_PATH} is a dry run; refusing to show simulated results.`);
  }
  return report;
}
