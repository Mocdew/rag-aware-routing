import Link from "next/link";
import { SetupCardsGrid } from "@/components/SetupCardsGrid";
import { EXPERIMENTS, TOTAL_PUBLIC_TRIES } from "@/data/benchmark";

const HERO_PILLARS = [
  {
    num: "1",
    title: "FAISS runs before the router chooses a model",
    body: "Every question goes through local vector search first: BAAI/bge-small-en-v1.5 embeddings by default, lightweight TF-IDF on this live demo. Before spending a single LLM token, the gateway inspects top-k cosine scores, margins, softmax entropy, and source-file spread.",
  },
  {
    num: "2",
    title: "The prompts look easy on purpose",
    body: "A 12-word outage question or an 11-word GraphQL question looks like a routine FAQ to a query-only classifier. Underneath, retrieval either scatters across four policy files or comes back completely flat.",
  },
  {
    num: "3",
    title: "We change one routing signal at a time",
    body: "Each setup holds the corpus, top-k chunks, and system prompt fixed while changing only the router: pinned 20B, query-only rules, RAG-aware retrieval signals, or pinned 120B flagship.",
  },
  {
    num: "4",
    title: "We grade both faithfulness and wasted spend",
    body: "Every try will be graded against the NexusCloud source docs for missed exclusions or fabricated citations, while logging exact token spend against what Always-Top would have cost.",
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
      "In progress — 400-query HotpotQA + NexusCloud benchmark split, oracle tier labels via LLM judge, TF-IDF Logistic Regression (v2), and tabular RAG-aware classifier (v3).",
  },
  {
    phase: "Week 3",
    detail:
      "Next — Post-generation citation faithfulness checker for cheap → mid → top cascade escalation and Pareto cost-quality threshold sweeps.",
  },
  {
    phase: "Week 4",
    detail:
      "Production — Containerized FastAPI gateway deployment and full public JSONL transcript archive.",
  },
];

export default function HomePage() {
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
          count how often cheaper models break faithfulness—and how much
          flagship spend is wasted. The {TOTAL_PUBLIC_TRIES} tries shown below are
          illustrative examples, not measured results.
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
            Raw numbers and cost savings
          </Link>
        </div>
      </section>

      {/* Results section */}
      <section className="border-t border-line pt-10">
        <h2 className="text-[22px] font-semibold text-ink">Illustrative results</h2>

        <div>
          {EXPERIMENTS.map((exp) => (
            <article
              key={exp.slug}
              className="mt-10 border-b border-line pb-12 last:border-b-0 last:pb-4"
            >
              <p className="text-[13px] text-faint">
                Experiment {exp.number}, {exp.date}, {exp.totalTries} tries
              </p>

              <h3 className="mt-1.5 text-[22px] font-semibold leading-snug text-ink">
                <Link
                  href={`/experiments/${exp.slug}`}
                  className="hover:underline"
                >
                  {exp.title}
                </Link>
              </h3>

              <p className="mt-2.5 max-w-3xl text-[16px] leading-relaxed text-muted">
                {exp.lead}
              </p>

              <div className="mt-8">
                <SetupCardsGrid setups={exp.setups} />
              </div>

              <div className="mt-7">
                <Link
                  href={`/experiments/${exp.slug}`}
                  className="text-[15px] text-ink underline underline-offset-4 hover:text-muted"
                >
                  Full results, every setup and every query
                </Link>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Roadmap section */}
      <section className="mt-12 border-t border-line pt-10">
        <h2 className="text-[22px] font-semibold text-ink">What comes next</h2>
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
