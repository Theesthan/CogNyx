import { getJson, ApiError } from "./api.js";
import { h, setPanel, errorBox } from "./dom.js";
import { renderSummary } from "./summary.js";
import { renderCost } from "./cost.js";
import { renderRoutes, renderFailures } from "./routes.js";
import { renderRequestList, renderTimeline } from "./inspector.js";

const state = { selected: null, recent: [] };
const $ = (id) => document.getElementById(id);
const PANELS = ["panel-summary", "panel-cost", "panel-routes", "panel-failures"];

function setBusy(busy) {
  for (const id of [...PANELS, "panel-inspector"]) {
    $(id).setAttribute("aria-busy", String(busy));
  }
  $("refresh").disabled = busy;
  $("status").textContent = busy ? "Loading." : "";
}

function setBadge(mode) {
  const badge = $("mode-badge");
  const known = mode === "replay" || mode === "live";
  badge.className = `badge badge-${known ? mode : "unknown"}`;
  badge.textContent = known ? `${mode} mode` : "mode unknown";
}

function failAll(err) {
  const message = err instanceof ApiError
    ? `${err.message} (${err.code}${err.status ? `, HTTP ${err.status}` : ""})` : "Unexpected error.";
  for (const id of PANELS) setPanel(id, errorBox(message));
  $("request-list").replaceChildren(errorBox(message));
  $("status").replaceChildren(errorBox(message));
}

async function selectRequest(requestId, key) {
  state.selected = requestId;
  renderRequestList(state.recent, state.selected, (id) => selectRequest(id, key));
  try {
    renderTimeline(await getJson(`/api/traces/${encodeURIComponent(requestId)}`, { key }));
  } catch (err) {
    $("timeline").replaceChildren(errorBox(err.message));
  }
}

async function refresh() {
  const key = $("api-key").value.trim();
  const params = { mode: $("mode-select").value, window_s: $("window-select").value };
  setBusy(true);
  try {
    const [summary, cost, recent] = await Promise.all([
      getJson("/api/metrics/summary", { key, params }),
      getJson("/api/cost/report", { key, params: { mode: params.mode } }),
      getJson("/api/requests/recent", { key, params: { limit: 50 } }),
    ]);
    setBadge(summary.execution_mode);
    renderSummary(summary);
    renderCost(cost);
    renderRoutes(summary);
    renderFailures(summary);
    state.recent = recent.requests;
    renderRequestList(state.recent, state.selected, (id) => selectRequest(id, key));
    const first = state.selected ?? state.recent[0]?.request_id;
    if (first) await selectRequest(first, key);
    else $("timeline").replaceChildren(h("p", { class: "empty" }, "No request to inspect."));
    $("status").textContent = "";
  } catch (err) {
    setBadge(null);
    failAll(err);
    if (err instanceof ApiError && err.code === "invalid_request") {
      $("status").append(h("p", { class: "muted" }, "Choose replay or live in the Mode selector."));
    }
  } finally {
    for (const id of [...PANELS, "panel-inspector"]) $(id).setAttribute("aria-busy", "false");
    $("refresh").disabled = false;
  }
}

$("controls").addEventListener("submit", (e) => { e.preventDefault(); refresh(); });
refresh();
