import { count, pct, usd } from "../lib/format";
import type { CacheDoc } from "../lib/types";
import type { Loadable } from "../lib/useLive";
import { PanelState } from "./PanelState";

// Prompt-cache diagnosis, admin only: it spans every tenant. A silent cache miss keeps the
// bill high with no error anywhere, so this panel names the prefix that broke it.
export function CachePanel({ cache }: { cache: Loadable<CacheDoc> }) {
  if (cache.state === "error" && cache.status === 403) {
    return <p className="empty">An admin key is needed here: this diagnosis spans every tenant.</p>;
  }
  if (cache.state !== "ok") return <PanelState loadable={cache} rows={3} />;
  const doc = cache.data;
  if (!doc.enabled) return <p className="empty">Cache diagnosis is off (COGNYX_CACHE_DIAGNOSTICS=off).</p>;
  if (!doc.report.n) {
    return <p className="empty">No provider calls observed yet, so there is no hit rate to show.</p>;
  }
  const hr = doc.report.hit_rate;
  return (
    <div className="cache">
      <dl className="kv kv-wide">
        <div>
          <dt>Hit rate</dt>
          <dd>{hr && hr.denominator ? `${pct(hr.value)}, ${count(hr.numerator)} of ${count(hr.denominator)} input tokens` : "no input tokens seen"}</dd>
        </div>
        <div><dt>Observed calls</dt><dd>{count(doc.report.n)}, newest kept</dd></div>
        <div><dt>Modeled saving</dt><dd>{usd(doc.report.modeled_savings_usd)}</dd></div>
      </dl>
      {doc.invalidators.length ? (
        <ul className="invalidators">
          {doc.invalidators.map((v) => (
            <li key={v.request_ids.join("|")}>
              <strong>{v.model_id}</strong>: {v.request_ids.join(" vs ")}.{" "}
              {v.first_difference_at === null
                ? "The prefixes diverge beyond the retained window."
                : `The prefixes diverge at character ${v.first_difference_at}.`}{" "}
              {count(v.wasted_input_tokens)} input tokens re-sent uncached.
              {v.excerpt_a !== null && (
                <span className="excerpt"><code>{v.excerpt_a}</code> vs <code>{v.excerpt_b}</code></span>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <p className="note">No varying prefixes found.</p>
      )}
      <p className="note">{doc.retention}</p>
    </div>
  );
}
