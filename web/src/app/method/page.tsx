import Link from "next/link";

const FEATURE_GROUPS = [
  {
    group: "Grounding confidence",
    items: [
      {
        sig: "top1_score, mean_topk_score, min_topk_score, std_topk_score",
        desc: "Cosine similarity summary over the top-k FAISS chunks. Very low top1_score (< 0.35 with BGE embeddings, < 0.15 with TF-IDF) signals weak retrieval support.",
      },
    ],
  },
  {
    group: "Peak sharpness & margin entropy",
    items: [
      {
        sig: "score_gap_1_2 (s₁ − s₂), score_gap_1_k (s₁ − sₖ)",
        desc: "Measures whether rank-1 dominates rank-2 or ties inside a crowded neighborhood. Sharp single-chunk lookups typically clear score_gap_1_2 >= 0.06 (0.09 with TF-IDF).",
      },
      {
        sig: "score_entropy (τ = 0.10)",
        desc: "Normalized Shannon entropy of temperature-scaled softmax similarities in [0, 1]. Out-of-corpus dense retrieval traps push score_entropy above 0.995 even when raw cosine scores hover near 0.70.",
      },
    ],
  },
  {
    group: "Multi-document dispersion",
    items: [
      {
        sig: "unique_doc_count, doc_dispersion (unique_docs / k), doc_entropy",
        desc: "Tracks how many distinct source documents appear in top-k. When evidence scatters across 4–5 files (doc_dispersion >= 0.80), small 20B models frequently miss cross-document exceptions.",
      },
    ],
  },
  {
    group: "Scale & token budget signals",
    items: [
      {
        sig: "query_char_len, query_word_count, context_token_estimate",
        desc: "Surface prompt length and retrieved context size (~chars / 4). Useful alongside retrieval signals, unreliable on their own.",
      },
    ],
  },
];

export default function MethodPage() {
  return (
    <div className="pt-10 sm:pt-14 max-w-3xl space-y-12">
      <div>
        <h1 className="text-[30px] font-semibold leading-tight text-ink sm:text-[38px]">
          Method
        </h1>
        <p className="mt-4 text-[17px] leading-relaxed text-muted">
          Most LLM routers classify the user&apos;s raw prompt before retrieval runs. In
          RAG, difficulty depends just as much on what comes back from the vector index as
          on how the question is phrased.
        </p>
      </div>

      {/* Section 1: Retrieve-First Architecture */}
      <section className="border-t border-line pt-10 space-y-4">
        <h2 className="text-[22px] font-semibold text-ink">
          Retrieve first, route second
        </h2>
        <p className="text-[15.5px] leading-relaxed text-muted">
          Every request passes through <code>RAGPipeline.retrieve(query, top_k=5)</code>{" "}
          before any LLM tier is selected. Using local ONNX{" "}
          <code>BAAI/bge-small-en-v1.5</code> embeddings and an in-memory FAISS inner-product
          index over 700-character overlapping chunks, retrieval and feature extraction take
          roughly 5 to 15 milliseconds on CPU—less than 3% of a single LLM call. This live demo
          uses lightweight TF-IDF vectors instead, with their own routing cutoffs.
        </p>
        <pre className="overflow-x-auto rounded-lg bg-wash p-4 font-mono text-[13px] leading-relaxed text-ink">
{`Query ──► FAISS top-k (BGE-small or TF-IDF)
             │
             ├──► RetrievalFeatures (13 pre-generation signals)
             │         │
             │         ▼
             └──► Router(query, features) ──► CHEAP (20B) | MID (27B) | TOP (120B)
                                                    │
                                                    ▼
                                            logs/cost_log.jsonl`}
        </pre>
      </section>

      {/* Section 2: 13 Signals */}
      <section className="border-t border-line pt-10 space-y-6">
        <h2 className="text-[22px] font-semibold text-ink">
          The thirteen retrieval signals
        </h2>
        <p className="text-[15.5px] leading-relaxed text-muted">
          <code>extract_retrieval_features()</code> in{" "}
          <code>src/rag_router/rag/features.py</code> computes a flat 13-float vector ready
          for both rule thresholds and tabular classifiers:
        </p>

        <div className="space-y-6">
          {FEATURE_GROUPS.map((g) => (
            <div key={g.group} className="space-y-2.5">
              <h3 className="text-[16px] font-semibold text-ink">{g.group}</h3>
              <dl className="space-y-3 border-l border-line pl-4">
                {g.items.map((it) => (
                  <div key={it.sig} className="space-y-1">
                    <dt className="font-mono text-[13.5px] font-semibold text-ink">
                      {it.sig}
                    </dt>
                    <dd className="text-[15px] leading-relaxed text-muted">
                      {it.desc}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          ))}
        </div>
      </section>

      {/* Section 3: Grading & Counterfactual Cost */}
      <section className="border-t border-line pt-10 space-y-4">
        <h2 className="text-[22px] font-semibold text-ink">
          How faithfulness and savings are graded
        </h2>
        <p className="text-[15.5px] leading-relaxed text-muted">
          Every model tier receives the exact same retrieved context block and system prompt
          requiring bracketed <code>[doc_id]</code> citations and explicit abstention when
          context is missing.
        </p>
        <ol className="list-decimal space-y-2.5 pl-5 text-[15px] leading-relaxed text-muted">
          <li>
            <strong className="text-ink">Unfaithful / failed (coral red):</strong> The
            reply omits a governing exception chunk, states an inverted policy outcome, or
            invents configuration settings on an out-of-corpus trap.
          </li>
          <li>
            <strong className="text-ink">False citation marker (center dot):</strong> The
            reply attaches a real <code>[doc_id]</code> from the retrieved chunks to a
            fabricated or contradicted claim.
          </li>
          <li>
            <strong className="text-ink">Counterfactual Always-Top spend:</strong>{" "}
            <code>CostLogger</code> prices each run&apos;s exact prompt and completion
            tokens at both the chosen tier and <code>ModelTier.TOP</code> (
            <code>$1.00 / $4.00</code> per 1M) to compute true dollar and percentage
            savings.
          </li>
        </ol>

        <div className="pt-3">
          <Link
            href="/playground"
            className="text-[15px] text-ink underline underline-offset-4 hover:text-muted"
          >
            Test any query against the live FAISS index in the Playground →
          </Link>
        </div>
      </section>
    </div>
  );
}
