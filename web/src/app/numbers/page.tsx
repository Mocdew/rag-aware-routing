import { FrontierChart } from "@/components/FrontierChart";
import { FrontierPending } from "@/components/FrontierPending";
import { FrontierTable } from "@/components/FrontierTable";
import { ModelIcon } from "@/components/ModelIcon";
import { PolicyTable } from "@/components/PolicyTable";
import { ResultsPending } from "@/components/ResultsPending";
import { loadFrontier } from "@/data/frontier";
import { loadReport } from "@/data/report";
import { TIER_CATALOG } from "@/data/tiers";

const SOURCE_NAMES: Record<string, string> = {
  nexus: "NexusCloud questions",
  "nexus-hard": "Harder NexusCloud questions",
  hotpotqa: "HotpotQA questions",
};

const signed = (value: number) => `${value >= 0 ? "+" : ""}${value.toFixed(1)}`;

export default function NumbersPage() {
  const report = loadReport();
  const diff = report?.v3_vs_v2;
  const frontier = loadFrontier();

  return (
    <div className="pt-10 sm:pt-14">
      <div className="max-w-3xl">
        <h1 className="text-[30px] font-semibold leading-tight text-ink sm:text-[38px]">
          Numbers
        </h1>
        <p className="mt-4 text-[17px] leading-relaxed text-muted">
          How often each router gives a good answer, and what it costs.
        </p>
      </div>

      {/* Top callout */}
      <div className="mt-8 rounded-lg bg-wash p-4 text-[14px] leading-relaxed text-muted">
        <strong className="font-semibold text-ink">How savings are counted:</strong>{" "}
        every answer is priced with the reference token prices below, not with what the
        provider charged. Savings compare that with the cost of the top tier&apos;s own
        answers to the same questions.
      </div>

      <section className="mt-12">
        <h2 className="text-[22px] font-semibold text-ink">Results</h2>
        {report && diff ? (
          <>
            <p className="mt-3 max-w-3xl text-[15px] leading-relaxed text-muted">
              {report.test_queries_labeled} of {report.test_queries_total} test questions
              are scored
              {report.test_queries_labeled < report.test_queries_total &&
                ", so these results will change"}
              . No tier gave a good answer to {report.unsolved_by_any_tier} of them.
            </p>
            <PolicyTable caption="All test questions" policies={report.policies} />
            <p className="mt-5 max-w-3xl text-[15px] leading-relaxed text-muted">
              <strong className="text-ink">Do retrieval signals help?</strong> Router v3
              against v2: pass rate {signed(diff.pass_rate_diff * 100)} points (95% CI{" "}
              {signed(diff.pass_rate_ci[0] * 100)} to {signed(diff.pass_rate_ci[1] * 100)}
              ), cost {signed(diff.cost_diff_pct)}% (95% CI {signed(diff.cost_diff_ci[0])}%
              to {signed(diff.cost_diff_ci[1])}%). An interval that includes zero means no
              clear difference.
            </p>
            {Object.entries(report.by_source).map(([source, policies]) => (
              <PolicyTable
                key={source}
                caption={`${SOURCE_NAMES[source] ?? source} (${policies[0]?.queries ?? 0})`}
                policies={policies}
              />
            ))}
          </>
        ) : (
          <ResultsPending />
        )}
      </section>

      <section className="mt-12">
        <h2 className="text-[22px] font-semibold text-ink">Cost against quality</h2>
        {frontier ? (
          <>
            <p className="mt-3 max-w-3xl text-[15px] leading-relaxed text-muted">
              Each point is one strategy at one threshold, on{" "}
              {frontier.report.test_queries_labeled} of{" "}
              {frontier.report.test_queries_total} test questions. The large
              markers are fixed strategies and thresholds chosen on the training questions.
              One is on the frontier when no other large marker is at least as good and as
              cheap, and better on one of the two.
            </p>
            <FrontierChart svg={frontier.svg} />
            <FrontierTable
              caption="Fixed strategies, and thresholds chosen on the training questions"
              points={frontier.report.points}
            />
            <p className="mt-5 max-w-3xl text-[15px] leading-relaxed text-muted">
              The cascade pays for every attempt, so it can cost more than always using the
              top tier. Its saving is then negative. The curves show what other thresholds
              would have done on the test questions. They were not used to choose one.
            </p>
          </>
        ) : (
          <FrontierPending />
        )}
      </section>

      {/* Tier Pricing Table */}
      <section id="tier-pricing" className="mt-12">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] border-collapse text-left">
            <caption className="pb-2 text-left font-mono text-[13px] text-faint">
              Models and reference prices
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
    </div>
  );
}
