import { h, setPanel, empty } from "./dom.js";
import { barChart, legend } from "./charts.js";

const LABELS = {
  small_accepted: "small, accepted",
  strong_escalated: "strong, escalated",
  strong_direct: "strong, direct",
  cache_exact: "cache, exact",
  cache_semantic: "cache, semantic",
  unserved: "unserved",
};
const COLORS = {
  small_accepted: "var(--c-small)", strong_escalated: "var(--c-escalated)",
  strong_direct: "var(--c-strong)", cache_exact: "var(--c-cache)",
  cache_semantic: "var(--c-cache)", unserved: "var(--c-fail)",
};

export function renderRoutes(summary) {
  const { counts, denominator } = summary.route_distribution;
  if (!denominator) {
    setPanel("panel-routes", empty("No requests in this scope: there is no distribution."));
    return;
  }
  const rows = Object.entries(counts).map(([k, v]) =>
    ({ label: LABELS[k] ?? k, value: v, color: COLORS[k] }));
  const chart = barChart(rows, { denominator, title: `Requests by final route, out of ${denominator}` });
  const table = h("table", {}, h("caption", {}, "Counts (same data as the chart)"),
    h("tbody", {}, rows.map((r) => h("tr", {}, h("th", { scope: "row" }, r.label),
      h("td", { class: "num" }, `${r.value} of ${denominator}`)))));
  setPanel("panel-routes", chart, table);
}

export function renderFailures(summary) {
  const f = summary.failures;
  if (!f.denominator) {
    setPanel("panel-failures", empty("No requests in this scope."));
    return;
  }
  if (!f.unserved_requests) {
    setPanel("panel-failures", h("p", {},
      `0 of ${f.denominator} requests went unserved in this scope and time range.`),
      h("p", { class: "muted" }, "Rejected drafts are not failures: they were escalated and still cost money."));
    return;
  }
  const rows = Object.entries(f.by_last_status).map(([k, v]) =>
    ({ label: `last attempt: ${k}`, value: v, color: "var(--c-fail)" }));
  setPanel("panel-failures",
    h("p", {}, `${f.unserved_requests} of ${f.denominator} requests were never served.`),
    barChart(rows, { denominator: f.denominator, title: "Unserved requests by last attempt status" }),
    h("p", { class: "muted" }, "Failed and timed-out requests count as quality failures and keep their cost."));
}
