import Link from "next/link";
import { PolicyTable } from "@/components/PolicyTable";
import { ResultsPending } from "@/components/ResultsPending";
import { loadReport } from "@/data/report";

const HERO_PILLARS = [
  {
    num: "1",
    title: "FAISS runs before the router chooses a model",
    body: "Every question goes through local vector search first: BAAI/bge-small-en-v1.5 embeddings by default, lightweight TF-IDF on this live demo. Before spending a single LLM token, the gateway inspects top-k cosine scores, margins, softmax entropy, and source-file spread.",
  },
  {
    num: "2",
    title: "Short questions can still be hard",
    body: "A one-line question can need rules from several policy files, or ask about something the docs never cover. A router that only reads the question can't see that. One that reads the search results might.",
  },
  {
    num: "3",
    title: "Only the router changes",
    body: "Every router sees the same questions, the same retrieved chunks and the same system prompt. We compare fixed tiers, rules, a query-only model and a RAG-aware model.",
  },
  {
    num: "4",
    title: "We measure both quality and cost",
    body: "Each answer is scored for correctness and for sticking to its sources, then priced against what always using the top tier would have cost.",
  },
];

const ROADMAP = [
  {
    phase: "Week 1",
    detail:
      "Shipped — FAISS + local FastEmbed pipeline, 13 pre-generation retrieval signals, 3-tier LiteLLM/Groq gateway, and JSONL counterfactual cost logger.",
  },
  {
    phase: "Week 2",
    detail:
      "Shipped as a prototype — The HotpotQA + NexusCloud benchmark and three routers: rules (v1), query-only (v2) and RAG-aware (v3). Labeling stopped on purpose at 111 of 467 questions, so small gaps may be noise.",
  },
  {
    phase: "Week 3",
    detail:
      "Shipped as a prototype — An answer checker, cheap → mid → top cascade, and cost-quality chart. On this sample the tuned cascade sends every question to the cheap tier.",
  },
  {
    phase: "Week 4",
    detail:
      "In progress — The gateway API can use every router and the cascade, and the benchmark write-up is in the repository. A Docker setup for the API and this site is written but not yet tested.",
  },
];

export default function HomePage() {
  const report = loadReport();
  return (
    <div>
      {/* Hero section */}
      <section className="pt-10 pb-14 sm:pt-14">
        <h1 className="max-w-3xl text-[32px] font-semibold leading-[1.15] text-ink sm:text-[40px]">
          RagRoute tests whether a router can pick the cheapest model that still
          answers from the docs.
        </h1>

        <p className="mt-5 max-w-2xl text-[17px] leading-relaxed text-muted">
          It is an open benchmark and retrieve-first LLM gateway. We run vector
          search first, extract thirteen grounding and dispersion signals, then
          measure how often cheaper models fall short and how much top-tier
          spend is wasted.
        </p>

        <ol className="mt-10 grid gap-x-10 gap-y-6 sm:grid-cols-2">
          {HERO_PILLARS.map((item) => (
            <li key={item.num} className="flex gap-4">
              <span className="font-mono text-[14px] leading-6 text-faint">
                {item.num}
              </span>
              <div>
                <h2 className="text-[15px] font-semibold text-ink">
                  {item.title}
                </h2>
                <p className="mt-1 text-[14.5px] leading-relaxed text-muted">
                  {item.body}
                </p>
              </div>
            </li>
          ))}
        </ol>

        <div className="mt-9 flex flex-wrap gap-x-6 gap-y-2 text-[15px] text-ink">
          <Link
            href="/method"
            className="underline underline-offset-4 hover:text-muted"
          >
            The method in full
          </Link>
          <Link
            href="/playground"
            className="underline underline-offset-4 hover:text-muted"
          >
            Try a live query in the gateway
          </Link>
          <Link
            href="/numbers"
            className="underline underline-offset-4 hover:text-muted"
          >
            Benchmark results
          </Link>
        </div>
      </section>

      {/* Results section */}
      <section className="border-t border-line pt-10">
        <h2 className="text-[22px] font-semibold text-ink">Results</h2>

        {report ? (
          <>
            <PolicyTable
              caption={`${report.test_queries_labeled} of ${report.test_queries_total} test questions`}
              policies={report.policies}
            />
            <p className="mt-5">
              <Link
                href="/numbers"
                className="text-[15px] text-ink underline underline-offset-4 hover:text-muted"
              >
                Full results
              </Link>
            </p>
          </>
        ) : (
          <ResultsPending />
        )}
      </section>

      {/* Roadmap section */}
      <section className="mt-12 border-t border-line pt-10">
        <h2 className="text-[22px] font-semibold text-ink">Project status</h2>
        <dl className="mt-6 max-w-3xl space-y-4 text-[15px]">
          {ROADMAP.map((row) => (
            <div
              key={row.phase}
              className="grid gap-y-1 sm:grid-cols-[6.5rem_minmax(0,1fr)] sm:gap-x-4"
            >
              <dt className="font-mono text-[13.5px] text-faint pt-0.5">
                {row.phase}
              </dt>
              <dd className="leading-relaxed text-muted">{row.detail}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
