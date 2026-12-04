import { h, s, setPanel, empty } from "./dom.js";
import { ROLE_COLORS, legend } from "./charts.js";
import { ms, usd, NA } from "./format.js";

const ROLE_LEGEND = [
  ["small draft", ROLE_COLORS.small_draft], ["strong direct", ROLE_COLORS.strong_direct],
  ["strong escalated", ROLE_COLORS.strong_escalated], ["cache hit", ROLE_COLORS.cache_exact],
  ["dashed outline: not accepted (rejected, error, timeout)", "transparent"],
];

export function renderRequestList(list, selected, onSelect) {
  const container = document.getElementById("request-list");
  if (!list.length) {
    container.replaceChildren(empty("No requests in this scope yet."));
    return;
  }
  container.replaceChildren(...list.map((r) => {
    const b = h("button", { type: "button", "aria-pressed": String(r.request_id === selected) },
      `${r.request_id} `, h("span", { class: "muted" }, `${r.mode}, ${r.last_status}`));
    b.addEventListener("click", () => onSelect(r.request_id));
    return b;
  }));
}

function timelineSvg(view) {
  const rows = view.timeline;
  const width = 720, labelW = 160, rowH = 30, top = 22, right = 90;
  const plotW = width - labelW - right;
  const total = Math.max(view.end_to_end_ms, 1);
  const height = top + rows.length * rowH + 28;
  const x = (v) => labelW + (plotW * v) / total;
  const bars = rows.map((r, i) => {
    const y = top + i * rowH;
    const w = Math.max((plotW * r.duration_ms) / total, 2);
    const hatch = r.status !== "ok";
    return s("g", {},
      s("text", { x: labelW - 8, y: y + 17, "text-anchor": "end" }, r.role),
      s("rect", { x: x(r.offset_ms), y: y + 3, width: w, height: 18, rx: 3,
        fill: ROLE_COLORS[r.role] ?? "var(--c-neutral)", opacity: hatch ? 0.55 : 1,
        stroke: hatch ? "var(--ink)" : "none", "stroke-dasharray": hatch ? "4 2" : null }),
      s("text", { x: Math.min(x(r.offset_ms) + w + 6, width - right + 4), y: y + 17 },
        `${ms(r.duration_ms)} ${r.status}`));
  });
  const axis = s("g", {},
    s("line", { x1: labelW, x2: labelW + plotW, y1: top - 4, y2: top - 4, stroke: "var(--muted)" }),
    s("text", { x: labelW, y: 12, class: "muted-text" }, "0 ms"),
    s("text", { x: labelW + plotW, y: 12, "text-anchor": "end", class: "muted-text" }, ms(total)));
  const mark = view.watermark === "REPLAY"
    ? s("text", { x: width / 2, y: height / 2 + 24, "text-anchor": "middle", opacity: 0.14,
      "font-size": 96, "font-weight": 800, transform: `rotate(-12 ${width / 2} ${height / 2})`,
      "aria-hidden": "true", class: "watermark" }, "REPLAY")
    : null;
  const label = `Cascade timeline, mode ${view.watermark}, ${rows.length} attempts, ${ms(total)} end to end`;
  return s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label },
    s("title", {}, label), axis, bars, mark);
}

export function renderTimeline(doc) {
  const view = doc.inspector;
  const box = document.getElementById("timeline");
  if (!view.timeline.length) {
    box.replaceChildren(empty("No attempts recorded for this request in your scope."));
    return;
  }
  const detail = h("table", {}, h("caption", {}, `Attempts for ${doc.request_id}`),
    h("thead", {}, h("tr", {}, ["role", "model", "status", "in tok", "out tok", "harness tok",
      "cost", "usage source"].map((c) => h("th", {}, c)))),
    h("tbody", {}, view.timeline.map((r) => h("tr", {},
      h("td", {}, r.role), h("td", {}, r.model_id), h("td", {}, r.status),
      h("td", { class: "num" }, r.input_tokens ?? NA), h("td", { class: "num" }, r.output_tokens ?? NA),
      h("td", { class: "num" }, String(r.harness_overhead_tokens)),
      h("td", { class: "num" }, usd(r.cost_usd)), h("td", {}, r.usage_source)))));
  const liveNote = view.execution_mode === "live"
    ? h("p", { class: "muted" }, "Live durations are harness-dominated (about 21 s of CLI boot, ADR 0001); this is not gateway latency.")
    : h("p", { class: "muted" }, "Replay: durations are real measurements of the gateway path, with no model involved.");
  box.replaceChildren(timelineSvg(view), legend(ROLE_LEGEND), detail, liveNote, h("p", { class: "muted" }, view.note));
}
