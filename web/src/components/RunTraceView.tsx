import React from "react";
import { BenchmarkRun } from "@/data/benchmark";

export function RunTraceView({ run }: { run: BenchmarkRun }) {
  const f = run.features;

  return (
    <div className="space-y-8">
      {/* 4-step pipeline execution trace (<ol>) modeled after Intact's trace container */}
      <ol className="min-w-0 overflow-hidden rounded-xl border border-line bg-paper">
        {/* Step 1: Retrieve FAISS */}
        <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
          <span className="font-mono text-[14px] text-faint">1</span>
          <code className="font-mono text-[14px] sm:text-[15px] text-ink">
            retrieve_faiss{" "}
            <span className="text-muted">
              top_k={f.top_k} · BAAI/bge-small-en-v1.5
            </span>
          </code>
          <span className="col-start-2 sm:col-start-3 font-mono text-[13px] sm:text-[14px] text-muted sm:text-right">
            {run.ragLatencyMs.toFixed(1)} ms · {f.retrieved_count} chunks (
            {f.unique_doc_count} docs)
          </span>
        </li>

        {/* Step 2: Extract 13 RAG features */}
        <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
          <span className="font-mono text-[14px] text-faint">2</span>
          <code className="font-mono text-[14px] sm:text-[15px] text-ink">
            extract_features{" "}
            <span className="text-muted">
              top1={f.top1_score.toFixed(3)} · gap_1_2=
              {f.score_gap_1_2.toFixed(4)}
            </span>
          </code>
          <span className="col-start-2 sm:col-start-3 font-mono text-[13px] sm:text-[14px] text-muted sm:text-right">
            dispersion={f.doc_dispersion.toFixed(2)} · entropy=
            {f.score_entropy.toFixed(3)}
          </span>
        </li>

        {/* Step 3: Router decision */}
        <li className="grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6">
          <span className="font-mono text-[14px] text-faint">3</span>
          <code className="font-mono text-[14px] sm:text-[15px] text-ink">
            route_query{" "}
            <span className="text-muted">
              {run.routerName} → {run.selectedTier.toUpperCase()} (
              {run.modelLabel})
            </span>
          </code>
          <span className="col-start-2 sm:col-start-3 font-mono text-[13px] sm:text-[14px] text-muted sm:text-right">
            {run.savingsVsTopPct > 0.5
              ? `saved ${run.savingsVsTopPct.toFixed(0)}% vs top`
              : "baseline top price"}
          </span>
        </li>

        {/* Step 4: LLM generation & faithfulness outcome */}
        <li
          className={`grid grid-cols-[28px_minmax(0,1fr)] gap-y-1 border-t border-line px-5 py-4 sm:grid-cols-[40px_minmax(0,1fr)_auto] sm:items-baseline sm:gap-x-4 sm:px-6 ${
            run.failed ? "bg-redwash" : ""
          }`}
        >
          <span
            className={`font-mono text-[14px] ${
              run.failed ? "text-red" : "text-faint"
            }`}
          >
            4
          </span>
          <code
            className={`font-mono text-[14px] sm:text-[15px] ${
              run.failed ? "text-red" : "text-ink"
            }`}
          >
            generate_llm{" "}
            <span className={run.failed ? "text-red/80" : "text-muted"}>
              {run.modelSlug} · {run.promptTokens} in / {run.completionTokens}{" "}
              out
            </span>
          </code>
          <span
            className={`col-start-2 sm:col-start-3 font-mono text-[13px] sm:text-[14px] sm:text-right ${
              run.failed ? "text-red" : "text-muted"
            }`}
          >
            ${run.costUsd.toFixed(6)} · {run.llmLatencyMs.toFixed(0)} ms
            {run.failed && (
              <span className="ml-2.5 inline-block rounded bg-red px-2 py-0.5 align-[1px] font-sans text-[11px] font-semibold text-paper">
                {run.failureLabel || "Unfaithful"}
              </span>
            )}
          </span>
        </li>
      </ol>

      {/* Query prompt */}
      <figure className="space-y-2">
        <figcaption className="font-mono text-[12px] text-faint">
          User query
        </figcaption>
        <blockquote className="rounded-lg bg-wash px-4 py-3.5 font-mono text-[14px] leading-relaxed text-ink">
          {run.query}
        </blockquote>
      </figure>

      {/* Model reply */}
      <figure className="space-y-2">
        <figcaption className="font-mono text-[12px] text-faint">
          What {run.modelLabel} wrote
        </figcaption>
        <div className="whitespace-pre-line break-words font-code text-[15px] leading-[1.75] text-ink">
          {run.modelReply}
        </div>
      </figure>

      {/* Oracle grading & router rationale */}
      <div className="rounded-lg bg-wash p-4 text-[14px] leading-relaxed text-muted space-y-1.5">
        <p>
          <strong className={run.failed ? "text-red font-semibold" : "text-ink font-semibold"}>
            {run.failed ? "Why this try failed:" : "Why this try passed:"}
          </strong>{" "}
          {run.oracleNote}
        </p>
        <p className="font-mono text-[12.5px] text-faint">
          Router reason: {run.routingReason}
        </p>
      </div>

      {/* Top-k retrieved chunks */}
      <div className="space-y-3">
        <h3 className="font-mono text-[12px] text-faint">
          Top-{run.chunks.length} retrieved chunks from FAISS
        </h3>
        <div className="divide-y divide-line border-t border-b border-line">
          {run.chunks.map((c) => (
            <div key={c.chunk_id} className="py-3 space-y-1">
              <div className="flex items-baseline justify-between gap-4">
                <div className="flex items-baseline gap-2.5 min-w-0">
                  <span className="font-mono text-[12px] text-faint">
                    #{c.rank}
                  </span>
                  <span className="font-mono text-[13px] font-medium text-ink">
                    [{c.doc_id}]
                  </span>
                  <span className="truncate text-[14px] text-muted">
                    {c.title}
                  </span>
                </div>
                <span className="shrink-0 font-mono text-[13px] text-ink">
                  {c.score.toFixed(4)}
                </span>
              </div>
              <p className="pl-6 text-[13.5px] leading-relaxed text-muted">
                {c.excerpt}
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Expandable 13 retrieval features */}
      <details className="group">
        <summary className="cursor-pointer text-[14px] font-medium text-muted hover:text-ink">
          All 13 pre-generation retrieval signals (RetrievalFeatures)
        </summary>
        <div className="mt-3 grid grid-cols-2 gap-x-8 gap-y-2 rounded-lg bg-wash p-4 font-mono text-[13px] sm:grid-cols-3">
          <div>
            <span className="text-faint">top1_score:</span>{" "}
            <span className="text-ink">{f.top1_score.toFixed(4)}</span>
          </div>
          <div>
            <span className="text-faint">mean_topk:</span>{" "}
            <span className="text-ink">{f.mean_topk_score.toFixed(4)}</span>
          </div>
          <div>
            <span className="text-faint">min_topk:</span>{" "}
            <span className="text-ink">{f.min_topk_score.toFixed(4)}</span>
          </div>
          <div>
            <span className="text-faint">std_topk:</span>{" "}
            <span className="text-ink">{f.std_topk_score.toFixed(4)}</span>
          </div>
          <div>
            <span className="text-faint">gap_1_2:</span>{" "}
            <span className="text-ink">{f.score_gap_1_2.toFixed(4)}</span>
          </div>
          <div>
            <span className="text-faint">gap_1_k:</span>{" "}
            <span className="text-ink">{f.score_gap_1_k.toFixed(4)}</span>
          </div>
          <div>
            <span className="text-faint">score_entropy:</span>{" "}
            <span className="text-ink">{f.score_entropy.toFixed(4)}</span>
          </div>
          <div>
            <span className="text-faint">unique_docs:</span>{" "}
            <span className="text-ink">
              {f.unique_doc_count}/{f.retrieved_count}
            </span>
          </div>
          <div>
            <span className="text-faint">doc_dispersion:</span>{" "}
            <span className="text-ink">{f.doc_dispersion.toFixed(2)}</span>
          </div>
          <div>
            <span className="text-faint">doc_entropy:</span>{" "}
            <span className="text-ink">{f.doc_entropy.toFixed(4)}</span>
          </div>
          <div>
            <span className="text-faint">query_words:</span>{" "}
            <span className="text-ink">{f.query_word_count}</span>
          </div>
          <div>
            <span className="text-faint">query_chars:</span>{" "}
            <span className="text-ink">{f.query_char_len}</span>
          </div>
          <div>
            <span className="text-faint">ctx_tokens:</span>{" "}
            <span className="text-ink">~{f.context_token_estimate}</span>
          </div>
        </div>
      </details>
    </div>
  );
}
