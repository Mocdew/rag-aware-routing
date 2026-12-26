"use client";

import React, { useCallback, useEffect, useState } from "react";
import { ModelIcon } from "@/components/ModelIcon";
import { ModelTierKey, TIER_CATALOG } from "@/data/tiers";

function resolveApiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");
  if (configured) return configured;
  if (
    typeof window !== "undefined" &&
    (window.location.hostname === "localhost" ||
      window.location.hostname === "127.0.0.1") &&
    window.location.port === "3000"
  ) {
    return "http://127.0.0.1:8000";
  }
  return "";
}

// Browser only: an empty base means the API is on the same site.
function gatewayLabel(): string {
  return resolveApiBase() || window.location.origin;
}

interface RetrievalFeatures {
  top_k: number;
  retrieved_count: number;
  top1_score: number;
  min_topk_score: number;
  mean_topk_score: number;
  std_topk_score: number;
  score_gap_1_2: number;
  score_gap_1_k: number;
  score_entropy: number;
  unique_doc_count: number;
  doc_dispersion: number;
  doc_entropy: number;
  query_char_len: number;
  query_word_count: number;
  context_token_estimate: number;
}

interface ConnectedHealth {
  connected: true;
  liveCapable: boolean;
  groqConfigured: boolean;
  embeddingBackend: string;
  embeddingModel: string;
  indexedChunks: number;
}

type HealthState = ConnectedHealth | { connected: false };

interface ApiChunk {
  chunk: {
    chunk_id: string;
    doc_id: string;
    title: string;
    text: string;
  };
  score: number;
  rank: number;
}

interface ApiDecision {
  tier: ModelTierKey;
  reason: string;
  confidence: number;
}

interface ApiGeneration {
  request_id: string;
  tier: ModelTierKey;
  model: string;
  text: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  total_cost_usd: number;
  latency_ms: number;
  dry_run: boolean;
}

interface CascadeStep {
  tier: ModelTierKey;
  generation: ApiGeneration;
  check: { confidence: number; reason: string };
  escalated: boolean;
}

interface CascadeTrace {
  threshold: number;
  total_cost_usd: number;
  total_latency_ms: number;
  steps: CascadeStep[];
  interrupted_by: string | null;
}

type RouterChoice =
  | "rag-heuristic"
  | "query-only"
  | "v1"
  | "v2"
  | "v3"
  | "fixed"
  | "cascade";

interface SingleQueryResult {
  query: string;
  router_name: string;
  selected_tier: ModelTierKey;
  routing_reason: string;
  decisions: Record<string, ApiDecision>;
  retrieval: {
    chunks: ApiChunk[];
    features: RetrievalFeatures;
    latency_ms: number;
  };
  generation: ApiGeneration;
  counterfactual: {
    actual_cost_usd: number;
    always_top_cost_usd: number;
    savings_vs_top_usd: number;
    savings_vs_top_pct: number;
  };
  cascade: CascadeTrace | null;
  warnings: string[];
}

interface CompareTiersResult {
  query: string;
  retrieval: {
    chunks: ApiChunk[];
    features: RetrievalFeatures;
    latency_ms: number;
  };
  decisions: Record<string, ApiDecision>;
  generations: Record<ModelTierKey, ApiGeneration>;
  rag_router_savings_pct: number;
}

interface LogsState {
  summary: {
    total_requests: number;
    total_tokens: number;
    actual_cost_usd: number;
    always_top_cost_usd: number;
    savings_vs_top_usd: number;
    savings_vs_top_pct: number;
  };
  records: {
    request_id: string;
    timestamp_utc: string;
    router_name: string;
    query: string;
    tier: ModelTierKey;
    model: string;
    total_tokens: number;
    total_cost_usd: number;
    total_latency_ms: number;
    dry_run: boolean;
  }[];
}

const PRESETS = [
  {
    label: "Single-doc quota lookup",
    query: "What is the Pro plan rate limit and burst cap?",
  },
  {
    label: "4-doc outage × SLA join",
    query:
      "Do frozen webhook retries burn SLA credit eligibility during a strict-residency outage?",
  },
  {
    label: "Off-corpus GraphQL trap",
    query:
      "How do I configure GraphQL subscriptions and WebSocket heartbeats on a Starter workspace?",
  },
  {
    label: "SDK retry × idempotency trap",
    query:
      "Does the Python SDK reuse the same Idempotency-Key when retrying HTTP 503 region_isolated?",
  },
];

// FastAPI sends a string for its own errors and a list for invalid fields.
async function errorMessage(res: Response): Promise<string> {
  const detail = (await res.json().catch(() => null))?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => `${d.loc?.at(-1) ?? "request"}: ${d.msg}`)
      .join("; ");
  }
  return `HTTP ${res.status}`;
}

function cascadeSavings(pct: number): string {
  return pct < 0
    ? `cost ${Math.abs(pct).toFixed(1)}% more than Always-Top`
    : `saved ${pct.toFixed(1)}% vs Always-Top`;
}

function cascadeOutcome(
  step: CascadeStep,
  next: CascadeStep | undefined,
  interruptedBy: string | null
): string {
  if (next) return `below threshold, escalated to ${next.tier.toUpperCase()}`;
  if (interruptedBy) return `below threshold, but the next tier failed (${interruptedBy})`;
  return step.tier === "top" ? "kept, no stronger tier" : "met threshold, kept";
}

export default function PlaygroundPage() {
  const [health, setHealth] = useState<HealthState | null>(null);
  const [logs, setLogs] = useState<LogsState | null>(null);

  const [mode, setMode] = useState<"route" | "compare">("route");
  const [query, setQuery] = useState(PRESETS[1].query);
  const [routerChoice, setRouterChoice] =
    useState<RouterChoice>("rag-heuristic");
  const [fixedTier, setFixedTier] = useState<ModelTierKey>("cheap");
  const [cascadeThreshold, setCascadeThreshold] = useState(0.7);
  const [dryRunChoice, setDryRunChoice] = useState<boolean | null>(null);

  // Default to live calls when the gateway has a key, until the user picks.
  const dryRun = dryRunChoice ?? !(health?.connected && health.liveCapable);

  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<SingleQueryResult | null>(
    null
  );
  const [compareResult, setCompareResult] =
    useState<CompareTiersResult | null>(null);

  const refreshBackendState = useCallback(async () => {
    try {
      const [hRes, lRes] = await Promise.all([
        fetch(`${resolveApiBase()}/api/health`),
        fetch(`${resolveApiBase()}/api/logs?limit=10&include_dry_run=false`),
      ]);
      if (hRes.ok) {
        const h = await hRes.json();
        setHealth({
          connected: true,
          liveCapable: Boolean(h.live_capable),
          groqConfigured: Boolean(h.groq_configured),
          embeddingBackend: h.embedding_backend,
          embeddingModel: h.embedding_model,
          indexedChunks: h.indexed_chunks,
        });
      } else {
        setHealth({ connected: false });
      }
      if (lRes.ok) {
        setLogs(await lRes.json());
      }
    } catch {
      setHealth({ connected: false });
    }
  }, []);

  useEffect(() => {
    refreshBackendState();
  }, [refreshBackendState]);

  const handleExecute = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setErrorMsg(null);
    setSingleResult(null);
    setCompareResult(null);

    try {
      if (mode === "route") {
        const res = await fetch(`${resolveApiBase()}/api/query`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query,
            router: routerChoice,
            tier: fixedTier,
            cascade_threshold: cascadeThreshold,
            // v3 was trained on the top 8 results
            top_k: routerChoice === "v3" ? 8 : 5,
            dry_run: dryRun,
          }),
        });
        if (!res.ok) {
          throw new Error(await errorMessage(res));
        }
        const data: SingleQueryResult = await res.json();
        setSingleResult(data);
      } else {
        const res = await fetch(`${resolveApiBase()}/api/compare`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query,
            top_k: 5,
            dry_run: dryRun,
          }),
        });
        if (!res.ok) {
          throw new Error(await errorMessage(res));
        }
        const data: CompareTiersResult = await res.json();
        setCompareResult(data);
      }

      await refreshBackendState();
    } catch (err) {
      // fetch() throws a TypeError when the server can't be reached.
      if (err instanceof TypeError) {
        setHealth({ connected: false });
        setErrorMsg(`Can't reach the gateway at ${gatewayLabel()}.`);
      } else {
        setErrorMsg(err instanceof Error ? err.message : "Request failed");
      }
    } finally {
      setLoading(false);
    }
  };

  const activeRetrieval =
    mode === "route" ? singleResult?.retrieval : compareResult?.retrieval;
  const activeDecisions =
    mode === "route" ? singleResult?.decisions : compareResult?.decisions;

  return (
    <div className="pt-10 sm:pt-14">
      {/* Header */}
      <div className="max-w-3xl">
        <h1 className="text-[30px] font-semibold leading-tight text-ink sm:text-[38px]">
          Playground
        </h1>
        <p className="mt-4 text-[17px] leading-relaxed text-muted">
          Send any question through the retrieve-first gateway, inspect the thirteen
          FAISS retrieval signals before an LLM is chosen, or run all three tiers
          side-by-side.
        </p>
      </div>

      {/* Gateway connection banner */}
      <div className="mt-7 flex flex-wrap items-center justify-between gap-3 rounded-lg bg-wash px-4 py-3 font-mono text-[12.5px] text-muted">
        {health === null ? (
          <span>Checking FastAPI gateway…</span>
        ) : health.connected ? (
          <span>
            <strong className="text-ink">FastAPI connected</strong> ({gatewayLabel()}) ·{" "}
            {health.indexedChunks} FAISS chunks ({health.embeddingBackend}) ·{" "}
            {health.liveCapable
              ? "Live Groq key active"
              : health.groqConfigured
              ? "Live calls unavailable (dry-run mode)"
              : "No GROQ_API_KEY (dry-run mode)"}
          </span>
        ) : (
          <span>
            <strong className="text-ink">Gateway not running</strong> — start it with{" "}
            <code>uv run rag-router serve</code>, then send your question.
          </span>
        )}

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setMode("route")}
            className={`rounded-md px-2.5 py-1 transition-colors cursor-pointer ${
              mode === "route"
                ? "bg-paper text-ink font-semibold border border-line"
                : "text-muted hover:text-ink"
            }`}
          >
            Route a query
          </button>
          <button
            type="button"
            onClick={() => setMode("compare")}
            className={`rounded-md px-2.5 py-1 transition-colors cursor-pointer ${
              mode === "compare"
                ? "bg-paper text-ink font-semibold border border-line"
                : "text-muted hover:text-ink"
            }`}
          >
            Compare all 3 tiers
          </button>
        </div>
      </div>

      {/* Query Composer */}
      <form onSubmit={handleExecute} className="mt-8 space-y-4">
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => setQuery(p.query)}
              className={`rounded-lg border border-line px-3 py-1.5 font-mono text-[12px] transition-colors cursor-pointer ${
                query === p.query
                  ? "bg-wash text-ink"
                  : "text-muted hover:bg-wash hover:text-ink"
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div>
          <label htmlFor="rag-query" className="sr-only">
            RAG query
          </label>
          <textarea
            id="rag-query"
            rows={3}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask a question against the NexusCloud documentation corpus..."
            className="w-full rounded-xl border border-line bg-wash px-4 py-3.5 font-mono text-[14px] leading-relaxed text-ink placeholder:text-faint focus:outline-none focus:ring-1 focus:ring-ink"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3 font-mono text-[13px]">
            {mode === "route" && (
              <>
                <label className="flex items-center gap-2 text-muted">
                  <span>Router:</span>
                  <select
                    value={routerChoice}
                    onChange={(e) =>
                      setRouterChoice(e.target.value as RouterChoice)
                    }
                    className="rounded-lg border border-line bg-paper px-2.5 py-1.5 text-ink"
                  >
                    <option value="rag-heuristic">RAG-aware rules (13 signals)</option>
                    <option value="query-only">Query-only rules (retrieval-blind)</option>
                    <option value="v1">v1 (benchmarked rules)</option>
                    <option value="v2">v2 (trained, question only)</option>
                    <option value="v3">v3 (trained, with retrieval)</option>
                    <option value="fixed">Pinned fixed tier</option>
                    <option value="cascade">Cascade (cheap first)</option>
                  </select>
                </label>

                {routerChoice === "fixed" && (
                  <label className="flex items-center gap-2 text-muted">
                    <span>Tier:</span>
                    <select
                      value={fixedTier}
                      onChange={(e) =>
                        setFixedTier(e.target.value as ModelTierKey)
                      }
                      className="rounded-lg border border-line bg-paper px-2.5 py-1.5 text-ink"
                    >
                      <option value="cheap">CHEAP (gpt-oss-20b)</option>
                      <option value="mid">MID (Qwen 3.8 27B)</option>
                      <option value="top">TOP (gpt-oss-120b)</option>
                    </select>
                  </label>
                )}

                {routerChoice === "cascade" && (
                  <label className="flex items-center gap-2 text-muted">
                    <span>Escalate below:</span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={cascadeThreshold}
                      onChange={(e) =>
                        setCascadeThreshold(Number(e.target.value))
                      }
                      className="w-28 accent-current cursor-pointer"
                    />
                    <span className="text-ink">
                      {cascadeThreshold.toFixed(2)}
                    </span>
                  </label>
                )}
              </>
            )}

            {health?.connected && (
              <label className="inline-flex items-center gap-2 text-muted cursor-pointer">
                <input
                  type="checkbox"
                  checked={dryRun}
                  onChange={(e) => setDryRunChoice(e.target.checked)}
                  className="accent-current"
                />
                <span>Dry-run (zero API tokens)</span>
              </label>
            )}
          </div>

          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="rounded-lg border border-ink bg-ink px-4 py-2 font-mono text-[13px] font-medium text-paper transition-opacity hover:opacity-90 disabled:opacity-40 cursor-pointer"
          >
            {loading
              ? "Running pipeline…"
              : mode === "route"
              ? "Retrieve & route"
              : "Compare all 3 tiers"}
          </button>
        </div>
      </form>

      {errorMsg && (
        <div className="mt-6 rounded-lg bg-redwash px-4 py-3 font-mono text-[13px] text-red">
          Error: {errorMsg}
        </div>
      )}

      {/* Router Disagreement Comparison Strip */}
      {activeDecisions && (
        <section className="mt-10 border-t border-line pt-8">
          <h2 className="text-[18px] font-semibold text-ink">
            What the hand-written rules would pick
          </h2>
          <div className="mt-4 grid gap-6 md:grid-cols-2">
            {Object.entries(activeDecisions).map(([rName, dec]) => {
              const isRag = rName.includes("rag");
              const disagrees =
                activeDecisions["rag-heuristic-preview"]?.tier !==
                activeDecisions["query-only-rules"]?.tier;
              return (
                <div
                  key={rName}
                  className="border-b border-line pb-4 flex items-start justify-between gap-4"
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 text-[15px] font-semibold text-ink">
                      <ModelIcon
                        kind={isRag ? "rag-aware" : "query-only"}
                        size={16}
                      />
                      <span>
                        {isRag ? "RAG-aware rules" : "Query-only rules"}
                      </span>
                    </div>
                    <p className="text-[13.5px] leading-relaxed text-muted">
                      {dec.reason}
                    </p>
                  </div>
                  <div className="shrink-0 text-right font-mono">
                    <div
                      className={`text-[20px] font-semibold leading-none ${
                        !isRag && disagrees && dec.tier === "cheap"
                          ? "text-red"
                          : "text-ink"
                      }`}
                    >
                      {dec.tier.toUpperCase()}
                    </div>
                    <div className="mt-1 text-[11.5px] text-faint">
                      {TIER_CATALOG[dec.tier]?.label}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Mode 1 Output: Single Routed Execution Trace */}
      {mode === "route" && singleResult && (
        <section className="mt-10 space-y-8">
          {singleResult.warnings.map((warning) => (
            <p
              key={warning}
              className="rounded-lg bg-wash px-4 py-3 text-[14px] leading-relaxed text-muted"
            >
              {warning}
            </p>
          ))}
          <ol className="min-w-0 overflow-hidden rounded-xl border border-line bg-paper">
            <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
              <span className="font-mono text-[14px] text-faint">1</span>
              <code className="font-mono text-[14px] sm:text-[15px] text-ink">
                retrieve_faiss{" "}
                <span className="text-muted">
                  top_k={singleResult.retrieval.features.top_k}
                </span>
              </code>
              <span className="col-start-2 sm:col-start-3 font-mono text-[13px] text-muted sm:text-right">
                {singleResult.retrieval.latency_ms.toFixed(1)} ms ·{" "}
                {singleResult.retrieval.features.unique_doc_count} unique docs
              </span>
            </li>

            <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
              <span className="font-mono text-[14px] text-faint">2</span>
              <code className="font-mono text-[14px] sm:text-[15px] text-ink">
                extract_features{" "}
                <span className="text-muted">
                  top1={singleResult.retrieval.features.top1_score.toFixed(3)} ·
                  gap_1_2=
                  {singleResult.retrieval.features.score_gap_1_2.toFixed(4)}
                </span>
              </code>
              <span className="col-start-2 sm:col-start-3 font-mono text-[13px] text-muted sm:text-right">
                dispersion=
                {singleResult.retrieval.features.doc_dispersion.toFixed(2)} ·
                entropy=
                {singleResult.retrieval.features.score_entropy.toFixed(3)}
              </span>
            </li>

            {singleResult.cascade ? (
              <>
                <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
                  <span className="font-mono text-[14px] text-faint">3</span>
                  <code className="font-mono text-[14px] sm:text-[15px] text-ink">
                    start_cascade{" "}
                    <span className="text-muted">
                      threshold={singleResult.cascade.threshold.toFixed(2)}
                    </span>
                  </code>
                  <span className="col-start-2 sm:col-start-3 font-mono text-[13px] text-muted sm:text-right">
                    cheapest tier first
                  </span>
                </li>

                {singleResult.cascade.steps.map((step, i, steps) => (
                  <li
                    key={step.tier}
                    className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6"
                  >
                    <span className="font-mono text-[14px] text-faint">
                      {i + 4}
                    </span>
                    <code className="min-w-0 break-words font-mono text-[14px] sm:text-[15px] text-ink">
                      generate_llm{" "}
                      <span className="text-muted">
                        {step.tier.toUpperCase()} · {step.generation.model}
                      </span>
                    </code>
                    <span className="col-start-2 sm:col-start-3 font-mono text-[13px] text-muted sm:text-right">
                      ${step.generation.total_cost_usd.toFixed(6)} ·{" "}
                      {step.generation.latency_ms.toFixed(1)} ms
                      {step.generation.dry_run ? " (dry-run)" : ""}
                    </span>
                    <p className="col-start-2 text-[13.5px] leading-relaxed text-muted sm:col-end-4">
                      <span className="text-ink">
                        {step.generation.dry_run
                          ? "Simulated confidence"
                          : "Confidence"}{" "}
                        {step.check.confidence.toFixed(4)}
                      </span>
                      :{" "}
                      {cascadeOutcome(
                        step,
                        steps[i + 1],
                        singleResult.cascade?.interrupted_by ?? null
                      )}
                      .
                      {step.generation.dry_run ? "" : ` ${step.check.reason}`}
                    </p>
                  </li>
                ))}

                <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
                  <span className="font-mono text-[14px] text-faint">
                    {singleResult.cascade.steps.length + 4}
                  </span>
                  <code className="font-mono text-[14px] sm:text-[15px] text-ink">
                    return_answer{" "}
                    <span className="text-muted">
                      {singleResult.selected_tier.toUpperCase()} · total $
                      {singleResult.cascade.total_cost_usd.toFixed(6)} ·{" "}
                      {singleResult.cascade.total_latency_ms.toFixed(1)} ms
                    </span>
                  </code>
                  <span className="col-start-2 sm:col-start-3 font-mono text-[13px] text-ink sm:text-right">
                    {cascadeSavings(
                      singleResult.counterfactual.savings_vs_top_pct
                    )}
                    {singleResult.generation.dry_run ? " (estimate)" : ""}
                  </span>
                </li>
              </>
            ) : (
              <>
                <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
                  <span className="font-mono text-[14px] text-faint">3</span>
                  <code className="font-mono text-[14px] sm:text-[15px] text-ink">
                    route_query{" "}
                    <span className="text-muted">
                      {singleResult.router_name} →{" "}
                      {singleResult.selected_tier.toUpperCase()}
                    </span>
                  </code>
                  <span className="col-start-2 sm:col-start-3 font-mono text-[13px] text-ink sm:text-right">
                    {singleResult.counterfactual.savings_vs_top_pct > 0.5
                      ? `saved ${singleResult.counterfactual.savings_vs_top_pct.toFixed(
                          1
                        )}% vs Always-Top`
                      : "0% saved (Top tier)"}
                    {singleResult.generation.dry_run ? " (estimate)" : ""}
                  </span>
                </li>

                <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
                  <span className="font-mono text-[14px] text-faint">4</span>
                  <code className="font-mono text-[14px] sm:text-[15px] text-ink">
                    generate_llm{" "}
                    <span className="text-muted">
                      {singleResult.generation.model} ·{" "}
                      {singleResult.generation.prompt_tokens} in /{" "}
                      {singleResult.generation.completion_tokens} out
                    </span>
                  </code>
                  <span className="col-start-2 sm:col-start-3 font-mono text-[13px] text-muted sm:text-right">
                    ${singleResult.generation.total_cost_usd.toFixed(6)} ·{" "}
                    {singleResult.generation.latency_ms.toFixed(1)} ms
                    {singleResult.generation.dry_run ? " (dry-run)" : ""}
                  </span>
                </li>
              </>
            )}
          </ol>

          <figure className="space-y-2">
            <figcaption className="font-mono text-[12px] text-faint">
              {singleResult.generation.dry_run ? "Simulated answer" : "Answer"} (
              {singleResult.generation.model})
            </figcaption>
            <div className="whitespace-pre-line break-words rounded-lg bg-wash p-5 font-code text-[14.5px] leading-[1.75] text-ink">
              {singleResult.generation.text}
            </div>
          </figure>
        </section>
      )}

      {/* Mode 2 Output: 3-Tier Side-by-Side Comparison */}
      {mode === "compare" && compareResult && (
        <section className="mt-10 space-y-6">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-[20px] font-semibold text-ink">
              Three-tier execution on identical retrieved chunks
            </h2>
            <span className="font-mono text-[13px] text-muted">
              RAG-aware choice:{" "}
              <strong className="text-ink">
                {compareResult.decisions[
                  "rag-heuristic-preview"
                ]?.tier.toUpperCase()}
              </strong>{" "}
              ({compareResult.rag_router_savings_pct.toFixed(1)}% saved vs Top
              {compareResult.generations.cheap.dry_run ? ", estimate" : ""})
            </span>
          </div>

          <div className="divide-y divide-line border-t border-b border-line">
            {(["cheap", "mid", "top"] as ModelTierKey[]).map((t) => {
              const g = compareResult.generations[t];
              const isPicked =
                compareResult.decisions["rag-heuristic-preview"]?.tier === t;
              return (
                <div key={t} className="py-6 space-y-3">
                  <div className="flex flex-wrap items-baseline justify-between gap-4">
                    <div className="flex items-center gap-2.5">
                      <ModelIcon kind={t} size={16} />
                      <span className="text-[16px] font-semibold text-ink">
                        {t.toUpperCase()} · {TIER_CATALOG[t].label}
                      </span>
                      <span className="font-mono text-[12.5px] text-faint">
                        ({g.model})
                      </span>
                      {isPicked && (
                        <span className="rounded border border-line bg-wash px-2 py-0.5 font-mono text-[11px] text-ink">
                          RAG-aware pick
                        </span>
                      )}
                    </div>

                    <div className="font-mono text-[13px] text-muted">
                      {g.prompt_tokens} in / {g.completion_tokens} out ·{" "}
                      <span className="text-ink">
                        ${g.total_cost_usd.toFixed(6)}
                      </span>{" "}
                      · {g.latency_ms.toFixed(1)} ms
                    </div>
                  </div>

                  <div className="whitespace-pre-line break-words rounded-lg bg-wash p-4 font-code text-[14px] leading-relaxed text-ink">
                    {g.text}
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Shared Retrieval Signals & Top-k Chunks Inspector */}
      {activeRetrieval && (
        <section className="mt-12 border-t border-line pt-8 space-y-8">
          <div>
            <h3 className="text-[18px] font-semibold text-ink">
              Extracted retrieval signals (13 features)
            </h3>
            <div className="mt-4 grid grid-cols-2 gap-x-8 gap-y-2.5 rounded-lg bg-wash p-4 font-mono text-[13px] sm:grid-cols-4">
              <div>
                <span className="text-faint">top1_score:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.top1_score.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-faint">gap_1_2:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.score_gap_1_2.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-faint">score_entropy:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.score_entropy.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-faint">doc_dispersion:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.doc_dispersion.toFixed(2)}
                </span>
              </div>
              <div>
                <span className="text-faint">unique_docs:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.unique_doc_count}/
                  {activeRetrieval.features.retrieved_count}
                </span>
              </div>
              <div>
                <span className="text-faint">doc_entropy:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.doc_entropy.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-faint">mean_topk:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.mean_topk_score.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-faint">min_topk:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.min_topk_score.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-faint">std_topk:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.std_topk_score.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-faint">gap_1_k:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.score_gap_1_k.toFixed(4)}
                </span>
              </div>
              <div>
                <span className="text-faint">query_words:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.query_word_count}
                </span>
              </div>
              <div>
                <span className="text-faint">query_chars:</span>{" "}
                <span className="text-ink">
                  {activeRetrieval.features.query_char_len}
                </span>
              </div>
              <div>
                <span className="text-faint">ctx_tokens:</span>{" "}
                <span className="text-ink">
                  ~{activeRetrieval.features.context_token_estimate}
                </span>
              </div>
            </div>
          </div>

          <div>
            <h3 className="text-[18px] font-semibold text-ink">
              Top-{activeRetrieval.chunks.length} retrieved chunks
            </h3>
            <div className="mt-3 divide-y divide-line border-t border-b border-line">
              {activeRetrieval.chunks.map((item) => (
                <div key={item.chunk.chunk_id} className="py-3.5 space-y-1.5">
                  <div className="flex items-baseline justify-between gap-4">
                    <div className="flex items-baseline gap-2.5 min-w-0">
                      <span className="font-mono text-[12px] text-faint">
                        #{item.rank}
                      </span>
                      <span className="font-mono text-[13px] font-semibold text-ink">
                        [{item.chunk.doc_id}]
                      </span>
                      <span className="truncate text-[14px] text-muted">
                        {item.chunk.title}
                      </span>
                    </div>
                    <span className="shrink-0 font-mono text-[13px] text-ink">
                      {item.score.toFixed(4)}
                    </span>
                  </div>
                  <p className="pl-6 text-[13.5px] leading-relaxed text-muted">
                    {item.chunk.text}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Logged Cost & Savings Telemetry (logs/cost_log.jsonl) */}
      {logs && logs.summary.total_requests > 0 && (
        <section className="mt-14 border-t border-line pt-10">
          <div className="flex flex-wrap items-baseline justify-between gap-4">
            <h2 className="text-[20px] font-semibold text-ink">
              Gateway telemetry (<code>logs/cost_log.jsonl</code>)
            </h2>
            <p className="font-mono text-[13px] text-muted">
              {logs.summary.total_requests} live calls · Reference cost:{" "}
              <span className="text-ink">
                ${logs.summary.actual_cost_usd.toFixed(5)}
              </span>{" "}
              vs Always-Top ${logs.summary.always_top_cost_usd.toFixed(5)} (
              <strong className="text-ink">
                {Math.abs(logs.summary.savings_vs_top_pct).toFixed(1)}%{" "}
                {logs.summary.savings_vs_top_pct < 0 ? "more" : "saved"}
              </strong>
              )
            </p>
          </div>

          <div className="mt-5 overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left">
              <thead>
                <tr className="border-b border-line text-[13px] font-medium text-muted">
                  <th className="py-2.5 pr-4">Query</th>
                  <th className="py-2.5 pr-4">Router</th>
                  <th className="py-2.5 pr-4">Tier</th>
                  <th className="py-2.5 pr-4 text-right">Tokens</th>
                  <th className="py-2.5 pr-4 text-right">Ref Cost</th>
                  <th className="py-2.5 text-right">Mode</th>
                </tr>
              </thead>
              <tbody>
                {logs.records.map((rec) => (
                  <tr
                    key={`${rec.request_id}-${rec.timestamp_utc}`}
                    className="border-b border-line text-[13.5px]"
                  >
                    <td className="max-w-[260px] truncate py-3 pr-4 text-ink">
                      {rec.query}
                    </td>
                    <td className="py-3 pr-4 font-mono text-[12.5px] text-muted">
                      {rec.router_name}
                    </td>
                    <td className="py-3 pr-4 font-mono text-[12.5px] font-semibold text-ink">
                      {rec.tier.toUpperCase()}
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-[13px] text-muted">
                      {rec.total_tokens}
                    </td>
                    <td className="py-3 pr-4 text-right font-mono text-[13px] text-ink">
                      ${rec.total_cost_usd.toFixed(6)}
                    </td>
                    <td className="py-3 text-right font-mono text-[12px] text-faint">
                      {rec.dry_run ? "dry-run" : "live"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
