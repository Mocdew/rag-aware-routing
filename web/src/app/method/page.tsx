import Link from "next/link";

const FEATURE_GROUPS = [
  {
    group: "Grounding confidence",
    items: [
      {
        sig: "top1_score, mean_topk_score, min_topk_score, std_topk_score",
        desc: "Cosine similarity summary over the top-k FAISS chunks. Very low top1_score (< 0.35 with BGE embeddings, < 0.15 with TF-IDF) is treated as weak retrieval support.",
      },
    ],
  },
  {
    group: "Peak sharpness & margin entropy",
    items: [
      {
        sig: "score_gap_1_2 (s₁ − s₂), score_gap_1_k (s₁ − sₖ)",
        desc: "Measures whether rank-1 dominates rank-2 or ties inside a crowded neighborhood. The preview router treats score_gap_1_2 >= 0.06 (0.09 with TF-IDF) as a sharp single-chunk match.",
      },
      {
        sig: "score_entropy (τ = 0.10)",
        desc: "Normalized Shannon entropy of temperature-scaled softmax similarities in [0, 1]. Near 1 means no chunk stands out, which can happen when the docs don't cover the question.",
      },
    ],
  },
  {
    group: "Multi-document dispersion",
    items: [
      {
        sig: "unique_doc_count, doc_dispersion (unique_docs / k), doc_entropy",
        desc: "Tracks how many distinct source documents appear in top-k. Evidence spread across many files may mean the answer has to combine several of them. Whether that predicts which model is needed is what the benchmark tests.",
      },
    ],
  },
  {
    group: "Scale & token budget signals",
    items: [
      {
        sig: "query_char_len, query_word_count, context_token_estimate",
        desc: "Surface prompt length and retrieved context size (~chars / 4).",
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
          RAG, difficulty may depend just as much on what the search returns. This project
          tests that idea.
        </p>
      </div>

      {/* Section 1: Retrieve-First Architecture */}
      <section className="border-t border-line pt-10 space-y-4">
        <h2 className="text-[22px] font-semibold text-ink">
          Retrieve first, route second
        </h2>
        <p className="text-[15.5px] leading-relaxed text-muted">
          Every request passes through <code>RAGPipeline.retrieve(query)</code>{" "}
          before any LLM tier is selected. Using local ONNX{" "}
          <code>BAAI/bge-small-en-v1.5</code> embeddings and an in-memory FAISS inner-product
          index over 700-character overlapping chunks, this step runs on CPU and uses no LLM tokens. This
          live demo uses lightweight TF-IDF vectors instead, with their own routing cutoffs.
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
          How answers are graded
        </h2>
        <p className="text-[15.5px] leading-relaxed text-muted">
          Every model tier receives the exact same retrieved context block and system prompt
          requiring bracketed <code>[doc_id]</code> citations and explicit abstention when
          context is missing.
        </p>
        <ol className="list-decimal space-y-2.5 pl-5 text-[15px] leading-relaxed text-muted">
          <li>
            <strong className="text-ink">Clear cases first:</strong> simple checks settle
            answers that plainly contain, or plainly miss, the required facts.
          </li>
          <li>
            <strong className="text-ink">An LLM judge for the rest:</strong> it scores
            correctness and faithfulness from 0 to 1 without knowing which model wrote
            which answer. The lower score counts, and 0.8 or more is a pass. The judge is
            the top-tier model, so it may favour its own answers.
          </li>
          <li>
            <strong className="text-ink">The right tier:</strong> the cheapest one that
            passes. Routers are measured against that choice.
          </li>
          <li>
            <strong className="text-ink">Cost:</strong> token counts priced at each
            tier&apos;s reference rate, compared with always using the top tier.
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
