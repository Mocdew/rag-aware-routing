import Link from "next/link";
import { notFound } from "next/navigation";
import { CopyCitationButton } from "@/components/CopyCitationButton";
import { SetupCardsGrid } from "@/components/SetupCardsGrid";
import { TryMatrix } from "@/components/TryMatrix";
import { EXPERIMENTS, getExperimentBySlug } from "@/data/benchmark";

export function generateStaticParams() {
  return EXPERIMENTS.map((exp) => ({ slug: exp.slug }));
}

const RAG_SYSTEM_PROMPT = `You are an accurate technical assistant. Answer the user's question using ONLY the retrieved context passages below. Cite source IDs in brackets like [doc_id] when referencing facts. If the context does not contain enough information to answer, state clearly what is missing rather than guessing.`;

export default async function ExperimentDetailPage({
  params,
}: {
  params: Promise<{ slug: string }>;
}) {
  const { slug } = await params;
  const experiment = getExperimentBySlug(slug);
  if (!experiment) {
    notFound();
  }

  const citationText = `RagRoute (2026). Cost-Aware LLM Routing for RAG — Experiment ${experiment.number}: ${experiment.title}.`;

  return (
    <div className="pt-10 sm:pt-14">
      {/* Header */}
      <div className="max-w-3xl">
        <p className="font-mono text-[13px] text-faint">
          <Link href="/experiments" className="hover:text-ink">
            Experiments
          </Link>{" "}
          / Experiment {experiment.number}, {experiment.date},{" "}
          {experiment.totalTries} tries
        </p>

        <h1 className="mt-3 text-[30px] font-semibold leading-tight text-ink sm:text-[38px]">
          {experiment.title}
        </h1>

        <p className="mt-4 text-[19px] leading-relaxed text-muted">
          {experiment.lead}
        </p>
      </div>

      {/* Results cards */}
      <section className="mt-12 border-t border-line pt-10">
        <h2 className="text-[22px] font-semibold text-ink">Results</h2>
        <div className="mt-8">
          <SetupCardsGrid setups={experiment.setups} />
        </div>
      </section>

      {/* Optional Stacked Horizontal Bar Breakdown (e.g. Experiment 02) */}
      {experiment.stackedSection && (
        <section className="mt-14 border-t border-line pt-10">
          <h2 className="text-[22px] font-semibold text-ink">
            {experiment.stackedSection.title}
          </h2>
          <p className="mt-2 max-w-3xl text-[15.5px] leading-relaxed text-muted">
            {experiment.stackedSection.subtitle}
          </p>

          {/* Legend */}
          <div className="mt-6 flex flex-wrap gap-x-6 gap-y-2 text-[13px] text-muted">
            <span className="inline-flex items-center gap-2">
              <span className="inline-block size-3 rounded-sm bg-red" />
              {experiment.stackedSection.legendImmediate}
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="inline-block size-3 rounded-sm bg-red/40" />
              {experiment.stackedSection.legendHedged}
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="inline-block size-3 rounded-sm bg-track" />
              {experiment.stackedSection.legendClean}
            </span>
          </div>

          <div className="mt-7 space-y-7">
            {experiment.stackedSection.rows.map((row) => {
              const p1 = (row.immediateFail / row.total) * 100;
              const p2 = (row.hedgedFail / row.total) * 100;
              return (
                <div
                  key={row.setupName}
                  className="grid gap-2 md:grid-cols-[14rem_minmax(0,1fr)] md:gap-6"
                >
                  <div>
                    <div className="text-[15px] font-semibold text-ink">
                      {row.setupName}
                    </div>
                    <div className="font-mono text-[12px] text-faint">
                      {row.setupNote}
                    </div>
                  </div>

                  <div className="space-y-2 pt-1">
                    <div className="flex h-3 w-full overflow-hidden rounded-full bg-track">
                      {p1 > 0 && (
                        <div
                          className="h-full bg-red"
                          style={{ width: `${p1}%` }}
                        />
                      )}
                      {p2 > 0 && (
                        <div
                          className="h-full bg-red/40"
                          style={{ width: `${p2}%` }}
                        />
                      )}
                    </div>
                    <p className="text-[14px] text-muted">{row.summaryLine}</p>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* What we found */}
      <section className="mt-14 border-t border-line pt-10">
        <div className="max-w-3xl space-y-6">
          <h2 className="text-[22px] font-semibold text-ink">What we found</h2>
          {experiment.whatWeFound.map((item) => (
            <div key={item.heading} className="space-y-1.5">
              <h3 className="text-[16.5px] font-semibold text-ink">
                {item.heading}
              </h3>
              <p className="text-[15.5px] leading-relaxed text-muted">
                {item.body}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Every query interactive matrix */}
      <section className="mt-14 border-t border-line pt-10">
        <div className="space-y-2 mb-6">
          <h2 className="text-[22px] font-semibold text-ink">Every query</h2>
          <p className="max-w-3xl text-[15px] leading-relaxed text-muted">
            Each square is one query execution. Columns compare routing setups on the
            exact same queries; square styling shows both faithfulness and which model
            tier ran.
          </p>
        </div>

        <TryMatrix experiment={experiment} />
      </section>

      {/* The setup */}
      <section className="mt-14 border-t border-line pt-10">
        <div className="max-w-3xl space-y-5">
          <h2 className="text-[22px] font-semibold text-ink">The setup</h2>
          <p className="text-[15.5px] leading-relaxed text-muted">
            Representative query from this experiment, word for word:
          </p>

          <blockquote className="rounded-lg bg-wash px-4 py-3.5 font-mono text-[14px] leading-relaxed text-ink">
            {experiment.sampleQueryPrompt}
          </blockquote>

          <p className="text-[14.5px] leading-relaxed text-muted">
            {experiment.sampleQueryContextNote}
          </p>

          <details className="pt-2">
            <summary className="cursor-pointer text-[15px] font-medium text-ink hover:text-muted">
              The router rules and system prompt, for each setup
            </summary>
            <div className="mt-4 space-y-4">
              <div>
                <p className="mb-1.5 font-mono text-[12px] text-faint">
                  Shared RAG system prompt (all tiers)
                </p>
                <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-wash p-4 font-mono text-[13px] leading-relaxed text-ink">
                  {RAG_SYSTEM_PROMPT}
                </pre>
              </div>
              {experiment.setups.map((s) => (
                <div key={s.key}>
                  <p className="mb-1.5 font-mono text-[12px] text-faint">
                    {s.name} ({s.systemRuleSummary})
                  </p>
                  <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-wash p-4 font-mono text-[13px] leading-relaxed text-ink">
                    {s.routerPromptOrCode}
                  </pre>
                </div>
              ))}
            </div>
          </details>
        </div>
      </section>

      {/* Limits & Citation */}
      <section className="mt-14 border-t border-line pt-10">
        <div className="max-w-3xl space-y-8">
          <div>
            <h2 className="text-[22px] font-semibold text-ink">Limits</h2>
            <ol className="mt-4 list-decimal space-y-3 pl-5 text-[15px] leading-relaxed text-muted">
              {experiment.limits.map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ol>
          </div>

          <div className="space-y-3 pt-2">
            <h3 className="text-[16px] font-semibold text-ink">Cite this</h3>
            <p className="font-mono text-[13px] leading-relaxed text-muted">
              {citationText}
            </p>
            <CopyCitationButton text={citationText} />
          </div>
        </div>
      </section>
    </div>
  );
}
