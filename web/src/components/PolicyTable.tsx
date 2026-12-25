import type { PolicyResult } from "@/data/report";

const POLICY_NAMES: Record<string, string> = {
  "always-cheap": "Always cheap",
  "always-mid": "Always mid",
  "always-top": "Always top",
  "router-v1-rules": "Router v1 (rules)",
  "router-v2-query-ml": "Router v2 (query only)",
  "router-v3-rag-aware": "Router v3 (RAG-aware)",
  oracle: "Oracle (best possible choice)",
};

const pct = (share: number) => `${(share * 100).toFixed(0)}%`;

export function PolicyTable({
  caption,
  policies,
}: {
  caption: string;
  policies: PolicyResult[];
}) {
  return (
    <div className="mt-6 overflow-x-auto">
      <table className="w-full min-w-[720px] border-collapse text-left">
        <caption className="pb-2 text-left font-mono text-[13px] text-faint">
          {caption}
        </caption>
        <thead>
          <tr className="border-b border-line text-[13px] font-medium text-muted">
            <th className="py-3 pr-6">Policy</th>
            <th className="py-3 pr-6 text-right">Pass rate (95% CI)</th>
            <th className="py-3 pr-6 text-right">Avg quality</th>
            <th className="py-3 pr-6 text-right">Cost / query</th>
            <th className="py-3 pr-6 text-right">Saved vs top</th>
            <th className="py-3 text-right">Cheap / mid / top</th>
          </tr>
        </thead>
        <tbody className="font-mono text-[14px] text-ink">
          {policies.map((p) => (
            <tr key={p.policy} className="border-b border-line">
              <td className="py-3.5 pr-6 font-sans font-semibold">
                {POLICY_NAMES[p.policy] ?? p.policy}
              </td>
              <td className="py-3.5 pr-6 text-right">
                {(p.pass_rate * 100).toFixed(1)}%{" "}
                <span className="text-faint">
                  ({pct(p.pass_rate_ci[0])}–{pct(p.pass_rate_ci[1])})
                </span>
              </td>
              <td className="py-3.5 pr-6 text-right">{p.avg_quality.toFixed(2)}</td>
              <td className="py-3.5 pr-6 text-right">
                ${p.cost_per_query_usd.toFixed(6)}
              </td>
              <td className="py-3.5 pr-6 text-right">
                {p.savings_vs_top_pct.toFixed(1)}%
              </td>
              <td className="py-3.5 text-right text-muted">
                {pct(p.tier_share.cheap)} / {pct(p.tier_share.mid)} /{" "}
                {pct(p.tier_share.top)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
