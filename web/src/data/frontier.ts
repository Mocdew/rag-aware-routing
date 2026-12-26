import "server-only";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import type { ModelTierKey } from "./tiers";

/** One strategy at one threshold, scored on the test split. */
export interface FrontierPoint {
  strategy: string;
  label: string;
  /** Null for strategies without a threshold. */
  threshold: number | null;
  /** The threshold was chosen on the training split. */
  tuned: boolean;
  pass_rate: number;
  pass_rate_ci: [number, number];
  avg_quality: number;
  /** Includes every cascade attempt. */
  cost_per_query_usd: number;
  /** Negative when it costs more than always using the top tier. */
  savings_vs_top_pct: number;
  avg_latency_ms: number;
  avg_calls: number;
  tier_share: Record<ModelTierKey, number>;
  /** Always false for untuned sweep points. */
  on_frontier: boolean;
}

/** Mirrors `FrontierReport` (src/rag_router/eval/frontier_schemas.py). */
export interface FrontierReport {
  dry_run: boolean;
  test_queries_labeled: number;
  test_queries_total: number;
  train_queries_labeled: number;
  cost_weight: number;
  points: FrontierPoint[];
}

export interface Frontier {
  report: FrontierReport;
  /** Chart markup written by the same command, safe to inline because we generate it. */
  svg: string;
}

const RESULTS_DIR = path.join(process.cwd(), "..", "data", "benchmark", "results");
const REPORT_PATH = path.join(RESULTS_DIR, "frontier.json");
const SVG_PATH = path.join(RESULTS_DIR, "frontier.svg");

/**
 * The report and chart written by `rag-router frontier`, or null if there are none yet.
 * Simulated reports are refused.
 */
export function loadFrontier(): Frontier | null {
  if (!existsSync(REPORT_PATH)) return null;
  const report = JSON.parse(readFileSync(REPORT_PATH, "utf-8")) as FrontierReport;
  if (report.dry_run !== false) {
    throw new Error(`${REPORT_PATH} is a dry run; refusing to show simulated results.`);
  }
  return { report, svg: readFileSync(SVG_PATH, "utf-8") };
}
