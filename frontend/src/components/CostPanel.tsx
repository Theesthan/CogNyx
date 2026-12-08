import { count, ms, usd } from "../lib/format";
import type { CostColumn, CostDoc, Summary } from "../lib/types";
import type { Loadable } from "../lib/useLive";
import { ModeTag } from "./Badges";
import { PanelState } from "./PanelState";

// Provider spend and modeled cost side by side. They are never added together.
export function CostPanel({ cost, summary }: { cost: Loadable<CostDoc>; summary: Loadable<Summary> }) {
  if (cost.state !== "ok") return <PanelState loadable={cost} rows={4} />;
  const reports = Object.values(cost.data.reports);
  if (!reports.length) return <p className="empty">No attempts yet, so there is no cost report.</p>;
  return (
    <div className="cost">
      {reports.map((rep) =>
        rep ? (
          <div className="cost-mode" key={rep.mode}>
            <h3 className="cost-h">
              {count(rep.n_attempts)} attempts for {count(rep.n_requests)} requests <ModeTag mode={rep.mode} />
            </h3>
            <div className="cost-cols">
              <Column col={rep.columns.as_metered} title="Provider spend, as metered" />
              <Column col={rep.columns.modeled} title="Modeled cost, published prices" />
            </div>
            <p className="note">
              Price table {rep.price_table.version}, effective {rep.price_table.effective_date}. A billing
              estimate, not invoice data. {rep.notes.join(" ")}
            </p>
          </div>
        ) : null,
      )}
      <p className="note">{cost.data.comparison_note}</p>
      {summary.state === "ok" && <Latency s={summary.data} />}
    </div>
  );
}

function Column({ col, title }: { col: CostColumn; title: string }) {
  const total = col.c_total_usd;
  return (
    <div className="cost-col">
      <h4>{title}</h4>
      <p className="cost-big num">{usd(col.attempt_spend_known_usd)}</p>
      <p className="cost-sub">
        known spend on {count(col.rows_known + col.rows_no_provider_spend)} of {count(col.rows_total)} attempts
        {col.rows_unknown ? `, ${count(col.rows_unknown)} unknown` : ""}
      </p>
      <dl className="kv">
        <div><dt>C_total</dt><dd>{total === null ? "incomplete, not a total" : usd(total)}</dd></div>
        <div><dt>Allocated compute</dt><dd>{usd(col.allocated_compute_known_usd)}</dd></div>
        <div><dt>Harness preamble</dt><dd>{col.harness_included ? `${count(col.harness_overhead_tokens)} tokens, included` : "excluded"}</dd></div>
        <div><dt>Usage source</dt><dd>{col.usage_source}</dd></div>
      </dl>
    </div>
  );
}

function Latency({ s }: { s: Summary }) {
  const rows = Object.entries(s.attempt_latency_ms);
  if (!rows.length) return null;
  return (
    <div className="table-wrap">
      <table className="data compact stack">
        <caption>Recorded attempt duration by role</caption>
        <thead>
          <tr>
            <th scope="col">Role</th>
            <th scope="col" className="r">n</th>
            <th scope="col" className="r">p50</th>
            <th scope="col" className="r">p95</th>
            <th scope="col" className="r">p99</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([role, qv]) => (
            <tr key={role}>
              <th scope="row">{role}</th>
              <td className="r num" data-label="n">{count(qv.n)}</td>
              <td className="r num" data-label="p50">{ms(qv.p50)}</td>
              <td className="r num" data-label="p95">{ms(qv.p95)}</td>
              <td className="r num" data-label="p99">{ms(qv.p99)}{qv.descriptive_only ? ", descriptive" : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
