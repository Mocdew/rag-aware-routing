import Link from "next/link";
import { EXPERIMENTS, TOTAL_PUBLIC_TRIES } from "@/data/benchmark";

export default function ExperimentsIndexPage() {
  return (
    <div className="pt-10 sm:pt-14">
      <div className="max-w-3xl">
        <h1 className="text-[30px] font-semibold leading-tight text-ink sm:text-[38px]">
          Experiments
        </h1>
        <p className="mt-4 text-[17px] leading-relaxed text-muted">
          Each experiment isolates one failure mode of LLM routing in retrieval-augmented
          generation across {TOTAL_PUBLIC_TRIES} illustrative runs. Every setup keeps the FAISS
          index, top-5 chunks, and system instructions identical.
        </p>
      </div>

      <div className="mt-12 divide-y divide-line border-t border-b border-line">
        {EXPERIMENTS.map((exp) => (
          <article key={exp.slug} className="py-9">
            <p className="font-mono text-[12.5px] text-faint">
              Experiment {exp.number} · {exp.date} · {exp.totalTries} tries
            </p>

            <h2 className="mt-2 text-[22px] font-semibold leading-snug text-ink">
              <Link href={`/experiments/${exp.slug}`} className="hover:underline">
                {exp.title}
              </Link>
            </h2>

            <p className="mt-2.5 max-w-3xl text-[15.5px] leading-relaxed text-muted">
              {exp.lead}
            </p>

            <div className="mt-6 flex flex-wrap gap-x-8 gap-y-3 font-mono text-[13px]">
              {exp.setups.map((s) => (
                <div key={s.key} className="flex items-baseline gap-2">
                  <span className="text-muted">{s.name}:</span>
                  <span className={s.totalFailures > 0 ? "text-red" : "text-ink"}>
                    {s.totalFailures}/{s.totalTries} failed
                  </span>
                  <span className="text-faint">
                    ({s.savingsVsTopPct.toFixed(0)}% saved)
                  </span>
                </div>
              ))}
            </div>

            <div className="mt-5">
              <Link
                href={`/experiments/${exp.slug}`}
                className="text-[14.5px] text-ink underline underline-offset-4 hover:text-muted"
              >
                Read findings and inspect every query
              </Link>
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
