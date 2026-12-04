import { h, setPanel, empty } from "./dom.js";
import { usd } from "./format.js";

function column(col, title, blurb) {
  const unknown = col.rows_unknown;
  const rows = [
    ["C_total", usd(col.c_total_usd) + (col.c_total_usd === null ? " (incomplete: not a total)" : "")],
    ["Known attempt spend", usd(col.attempt_spend_known_usd)],
    ["Allocated compute (known)", usd(col.allocated_compute_known_usd)],
    ["Attempts costed", `${col.rows_known + col.rows_no_provider_spend} of ${col.rows_total}`],
    ["Unknown cost attempts", String(unknown)],
    ["Not metered", col.name === "as_metered" ? String(col.rows_unmetered) : "n/a"],
    ["Harness preamble tokens", String(col.harness_overhead_tokens)],
    ["Harness included", col.harness_included ? "yes" : "no (excluded from price)"],
    ["usage_source", col.usage_source],
  ];
  return h("div", {}, h("h3", {}, title), h("p", { class: "muted" }, blurb),
    h("table", {}, h("tbody", {}, rows.map(([k, v]) =>
      h("tr", {}, h("th", { scope: "row" }, k), h("td", { class: "num" }, v))))));
}

export function renderCost(doc) {
  const modes = Object.entries(doc.reports);
  if (!modes.length) {
    setPanel("panel-cost", empty("No attempts yet, so there is no cost report."));
    return;
  }
  const nodes = modes.map(([mode, rep]) => h("section", {},
    h("h3", {}, `Mode: ${mode.toUpperCase()} (${rep.n_attempts} attempts, ${rep.n_requests} requests)`),
    h("div", { class: "cols" },
      column(rep.columns.as_metered, "As metered",
        "The provider's own reported cost, harness preamble included."),
      column(rep.columns.modeled, "Modeled",
        "Published per-token prices on request tokens only; preamble excluded.")),
    h("p", { class: "muted" },
      `Price table ${rep.price_table.version} (effective ${rep.price_table.effective_date}). ` +
      "A billing estimate, not invoice data.")));
  setPanel("panel-cost", nodes, h("p", { class: "muted" }, doc.comparison_note));
}
