import Link from "next/link";
import { ModelIcon } from "@/components/ModelIcon";
import {
  EXPERIMENTS,
  TIER_CATALOG,
  TOTAL_PUBLIC_TRIES,
} from "@/data/benchmark";

export default function NumbersPage() {
  return (
    <div className="pt-10 sm:pt-14">
      <div className="max-w-3xl">
        <h1 className="text-[30px] font-semibold leading-tight text-ink sm:text-[38px]">
          Numbers
        </h1>
        <p className="mt-4 text-[17px] leading-relaxed text-muted">
          Every table below summarizes the {TOTAL_PUBLIC_TRIES} illustrative runs across
          Experiments 01–03, pairing unfaithful answer counts against monotonic reference
          token spend.
        </p>
      </div>

      {/* Top callout */}
      <div className="mt-8 rounded-lg bg-wash p-4 text-[14px] leading-relaxed text-muted">
        <strong className="font-semibold text-ink">How savings are counted:</strong>{" "}
        The figures on this page are illustrative, not measured from live model calls. To measure
        production cost-routing trade-offs without provider discount noise, every try is
        priced against the reference tier ladder in <code>.env.example</code> and compared
        against running the exact same prompt and completion token counts on{" "}
        <code>Always-Top</code> (<code>$1.00 / $4.00</code> per 1M tokens).
      </div>

      {/* Anchor index */}
      <div className="mt-10 grid gap-6 border-t border-b border-line py-6 sm:grid-cols-2 text-[14.5px]">
        <div className="space-y-1.5">
          <div className="font-mono text-[12px] text-faint">Reference ladder</div>
          <ul className="space-y-1">
            <li>
              <a
                href="#tier-pricing"
                className="text-ink underline underline-offset-4 hover:text-muted"
              >
                Configured model tiers & per-1M pricing
              </a>
            </li>
          </ul>
        </div>
        <div className="space-y-1.5">
          <div className="font-mono text-[12px] text-faint">Experiment tables</div>
          <ul className="space-y-1">
            {EXPERIMENTS.map((exp) => (
              <li key={exp.slug}>
                <a
                  href={`#${exp.slug}`}
                  className="text-ink underline underline-offset-4 hover:text-muted"
                >
                  Exp {exp.number}: {exp.title}
                </a>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Tier Pricing Table */}
      <section id="tier-pricing" className="mt-12">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] border-collapse text-left">
            <caption className="pb-2 text-left font-mono text-[13px] text-faint">
              Table 0 — Configured 3-tier model ladder (LiteLLM / Groq)
            </caption>
            <thead>
              <tr className="border-b border-line text-[13px] font-medium text-muted">
                <th className="py-3 pr-6">Tier</th>
                <th className="py-3 pr-6">LiteLLM slug</th>
                <th className="py-3 pr-6 text-right">Input ($ / 1M)</th>
                <th className="py-3 pr-6 text-right">Output ($ / 1M)</th>
                <th className="py-3">Target RAG workload</th>
              </tr>
            </thead>
            <tbody>
              {Object.values(TIER_CATALOG).map((t) => (
                <tr key={t.tier} className="border-b border-line">
                  <td className="py-3.5 pr-6">
                    <div className="flex items-center gap-2 text-[14px] font-semibold text-ink">
                      <ModelIcon kind={t.tier} size={16} />
                      <span>{t.tier.toUpperCase()}</span>
                    </div>
                  </td>
                  <td className="py-3.5 pr-6 font-mono text-[13.5px] text-ink">
                    {t.slug}
                  </td>
                  <td className="py-3.5 pr-6 text-right font-mono text-[14px] text-ink">
                    ${t.inputPer1M.toFixed(2)}
                  </td>
                  <td className="py-3.5 pr-6 text-right font-mono text-[14px] text-ink">
                    ${t.outputPer1M.toFixed(2)}
                  </td>
                  <td className="py-3.5 text-[14px] text-muted">{t.workload}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Per-experiment data tables */}
      {EXPERIMENTS.map((exp, idx) => (
        <section
          key={exp.slug}
          id={exp.slug}
          className="mt-14 border-t border-line pt-10"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-4">
            <h2 className="text-[20px] font-semibold text-ink">
              Experiment {exp.number}: {exp.title}
            </h2>
            <Link
              href={`/experiments/${exp.slug}`}
              className="text-[14px] text-muted underline underline-offset-4 hover:text-ink"
            >
              Inspect matrix & traces
            </Link>
          </div>

          <div className="mt-5 overflow-x-auto">
            <table className="w-full min-w-[720px] border-collapse text-left">
              <caption className="pb-2 text-left font-mono text-[13px] text-faint">
                Table {idx + 1} — Failures, false citations, tier mix (C / M / T), and
                reference spend across {exp.totalTries} tries
              </caption>
              <thead>
                <tr className="border-b border-line text-[13px] font-medium text-muted">
                  <th className="py-3 pr-6">Setup</th>
                  <th className="py-3 pr-6 text-right">Unfaithful</th>
                  <th className="py-3 pr-6 text-right">False citation</th>
                  <th className="py-3 pr-6 text-right">Tier mix (C/M/T)</th>
                  <th className="py-3 pr-6 text-right">Ref spend (USD)</th>
                  <th className="py-3 text-right">Saved vs Top</th>
                </tr>
              </thead>
              <tbody>
                {exp.setups.map((s) => {
                  const falseCites = s.slices.reduce(
                    (acc, sl) =>
                      acc + sl.runs.filter((r) => r.falseCitation).length,
                    0
                  );
                  return (
                    <tr key={s.key} className="border-b border-line">
                      <td className="py-3.5 pr-6 text-[14px] font-semibold text-ink">
                        {s.name}
                      </td>
                      <td
                        className={`py-3.5 pr-6 text-right font-mono text-[14px] ${
                          s.totalFailures > 0 ? "text-red" : "text-faint"
                        }`}
                      >
                        {s.totalFailures}/{s.totalTries}
                      </td>
                      <td
                        className={`py-3.5 pr-6 text-right font-mono text-[14px] ${
                          falseCites > 0 ? "text-red" : "text-faint"
                        }`}
                      >
                        {falseCites}/{s.totalTries}
                      </td>
                      <td className="py-3.5 pr-6 text-right font-mono text-[13.5px] text-muted">
                        {s.tierMix.cheap} / {s.tierMix.mid} / {s.tierMix.top}
                      </td>
                      <td className="py-3.5 pr-6 text-right font-mono text-[14px] text-ink">
                        ${s.totalCostUsd.toFixed(4)}
                      </td>
                      <td className="py-3.5 text-right font-mono text-[14px] text-ink">
                        {s.savingsVsTopPct.toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      ))}
    </div>
  );
}
