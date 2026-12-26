import type { FrontierPoint } from "@/data/frontier";

const STRATEGY_NAMES: Record<string, string> = {
  "router-v1-rules": "Router v1 (rules)",
  "router-v2-query-ml": "Router v2 (query only)",
  "router-v3-rag-aware": "Router v3 (RAG-aware)",
  cascade: "Cascade",
};

const pct = (share: number) => `${(share * 100).toFixed(0)}%`;

/** Fixed strategies and the points tuned on the training split, not the whole sweep. */
export function FrontierTable({
  caption,
  points,
}: {
  caption: string;
  points: FrontierPoint[];
}) {
  const rows = points.filter((p) => p.tuned || p.threshold === null);
  return (
    <div className="mt-6 overflow-x-auto">
      <table className="w-full min-w-[800px] border-collapse text-left">
        <caption className="pb-2 text-left font-mono text-[13px] text-faint">
          {caption}
        </caption>
        <thead>
          <tr className="border-b border-line text-[13px] font-medium text-muted">
            <th className="py-3 pr-6">Strategy</th>
            <th className="py-3 pr-6 text-right">Threshold</th>
            <th className="py-3 pr-6 text-right">Pass rate (95% CI)</th>
            <th className="py-3 pr-6 text-right">Cost / query</th>
            <th className="py-3 pr-6 text-right">Saved vs top</th>
            <th className="py-3 pr-6 text-right">Avg calls</th>
            <th className="py-3 text-right">On frontier</th>
          </tr>
        </thead>
        <tbody className="font-mono text-[14px] text-ink">
          {rows.map((p) => (
            <tr key={p.label} className="border-b border-line">
              <td className="py-3.5 pr-6 font-sans font-semibold">
                {STRATEGY_NAMES[p.strategy] ?? p.label}
              </td>
              <td className="py-3.5 pr-6 text-right">
                {p.threshold === null ? (
                  <span className="text-faint">none</span>
                ) : (
                  p.threshold.toFixed(2)
                )}
              </td>
              <td className="py-3.5 pr-6 text-right">
                {(p.pass_rate * 100).toFixed(1)}%{" "}
                <span className="text-faint">
                  ({pct(p.pass_rate_ci[0])}–{pct(p.pass_rate_ci[1])})
                </span>
              </td>
              <td className="py-3.5 pr-6 text-right">
                ${p.cost_per_query_usd.toFixed(6)}
              </td>
              <td className="py-3.5 pr-6 text-right">
                {p.savings_vs_top_pct.toFixed(1)}%
              </td>
              <td className="py-3.5 pr-6 text-right">{p.avg_calls.toFixed(2)}</td>
              <td className="py-3.5 text-right">
                {p.on_frontier ? "Yes" : <span className="text-faint">No</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
