import { h, setPanel, empty } from "./dom.js";
import { rateBar } from "./charts.js";
import { num, ratio, when, ms } from "./format.js";

function tile(k, v, d) {
  return h("div", { class: "tile" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v),
    h("div", { class: "d" }, d));
}

function rateTile(label, r) {
  if (!r || !r.denominator) {
    return tile(label, "n/a", "no samples: no gauge is drawn");
  }
  return h("div", { class: "tile" }, h("div", { class: "k" }, label),
    h("div", { class: "v" }, num(r.value, 3)), rateBar(r, label),
    h("div", { class: "d" }, ratio(r)));
}

export function renderSummary(summary) {
  if (!summary.sample_count) {
    setPanel("panel-summary", empty(
      "No attempts in this scope and time range. Nothing is shown rather than a zero."));
    return;
  }
  const tr = summary.time_range;
  const cov = summary.cost_coverage;
  const q = summary.quality;
  const sources = Object.entries(summary.usage_sources).map(([k, v]) => `${k}: ${v}`).join(", ");
  const tiles = h("div", { class: "tiles" },
    tile("Execution mode", String(summary.execution_mode).toUpperCase(),
      `modes in ledger: ${JSON.stringify(summary.modes_present)}`),
    tile("Requests", String(summary.n_requests), `${summary.sample_count} attempts (the sample)`),
    rateTile("Draft accepted", summary.accepted_rate),
    rateTile("Escalated", summary.escalated_rate),
    tile("As metered coverage", `${cov.as_metered.known}/${cov.as_metered.denominator}`,
      "attempts with a provider-metered cost"),
    tile("Modeled coverage", `${cov.modeled.known}/${cov.modeled.denominator}`,
      "attempts priceable from published rates"),
    tile("Quality labels", `${q.labeled}/${q.denominator}`,
      `${q.failed} failed counted as failures, ${q.unlabeled} unlabeled excluded`),
    tile("Cost source", sources || "n/a", "usage_source of the ledger rows"));
  const lat = Object.entries(summary.attempt_latency_ms).map(([role, qv]) => h("tr", {},
    h("td", {}, role), h("td", { class: "num" }, String(qv.n)), h("td", { class: "num" }, ms(qv.p50)),
    h("td", { class: "num" }, ms(qv.p95)),
    h("td", { class: "num" }, qv.descriptive_only ? `${ms(qv.p99)} (descriptive)` : ms(qv.p99))));
  const table = h("table", {}, h("caption", {}, "Recorded attempt duration by role"),
    h("thead", {}, h("tr", {}, ["role", "n", "p50", "p95", "p99"].map((c) => h("th", {}, c)))),
    h("tbody", {}, lat));
  const stage = summary.stage_quantiles
    ? h("p", { class: "muted" }, "Stage quantiles are available from telemetry (all tenants).")
    : h("p", { class: "muted" },
      "Stage quantiles (router, judge, cache) need the telemetry pipeline and the admin view.");
  setPanel("panel-summary", tiles,
    h("p", { class: "muted" }, `Time range ${when(tr.from)} to ${when(tr.to)}; scope ${summary.scope}.`),
    table, stage, ...summary.notes.map((n) => h("p", { class: "muted" }, n)));
}
