import { s, h } from "./dom.js";
import { num } from "./format.js";

export const ROLE_COLORS = {
  small_draft: "var(--c-small)",
  strong_direct: "var(--c-strong)",
  strong_escalated: "var(--c-escalated)",
  cache_exact: "var(--c-cache)",
  cache_semantic: "var(--c-cache)",
};
export const STATUS_COLORS = { ok: "var(--c-small)", rejected: "var(--c-escalated)" };

/** Horizontal bars: [{label, value, color}], with an explicit denominator in the caption. */
export function barChart(rows, { denominator, title }) {
  const width = 460, rowH = 26, labelW = 150, pad = 8;
  const max = Math.max(denominator || 0, ...rows.map((r) => r.value), 1);
  const height = rows.length * rowH + pad * 2;
  const bars = rows.map((r, i) => {
    const y = pad + i * rowH;
    const w = ((width - labelW - 70) * r.value) / max;
    return s("g", {},
      s("text", { x: labelW - 6, y: y + 15, "text-anchor": "end" }, r.label),
      s("rect", { class: "track", x: labelW, y: y + 3, width: width - labelW - 70, height: 16,
        rx: 3, opacity: 0.35 }),
      s("rect", { x: labelW, y: y + 3, width: Math.max(w, r.value > 0 ? 2 : 0), height: 16,
        rx: 3, fill: r.color ?? "var(--c-neutral)" }),
      s("text", { x: width - 64, y: y + 15 }, `${r.value} / ${denominator}`));
  });
  return s("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title },
    s("title", {}, title), bars);
}

/** A proportion bar with a 95% CI whisker. Only ever called with a non-empty denominator. */
export function rateBar(r, label) {
  const width = 300, x0 = 6, w = width - 12;
  const px = (v) => x0 + w * v;
  // A rate with no interval may omit the keys entirely rather than set them to null, and
  // `undefined === null` is false, so the whisker was drawn from NaN coordinates.
  const hasCi = r.ci_low !== null && r.ci_low !== undefined
    && r.ci_high !== null && r.ci_high !== undefined;
  const whisker = !hasCi ? null : s("g", { stroke: "var(--ink)", "stroke-width": 1.5 },
    s("line", { x1: px(r.ci_low), x2: px(r.ci_high), y1: 13, y2: 13 }),
    s("line", { x1: px(r.ci_low), x2: px(r.ci_low), y1: 8, y2: 18 }),
    s("line", { x1: px(r.ci_high), x2: px(r.ci_high), y1: 8, y2: 18 }));
  const summary = `${label}: ${num(r.value, 3)}, ${r.numerator} of ${r.denominator}`;
  return s("svg", { viewBox: `0 0 ${width} 26`, role: "img", "aria-label": summary },
    s("title", {}, summary),
    s("rect", { class: "track", x: x0, y: 5, width: w, height: 16, rx: 3, opacity: 0.4 }),
    s("rect", { x: x0, y: 5, width: Math.max(w * r.value, 1), height: 16, rx: 3,
      fill: "var(--c-small)", opacity: 0.85 }), whisker);
}

export function legend(items) {
  return h("div", { class: "legend" }, items.map(([label, color]) => {
    const swatch = h("span", { class: "swatch", "aria-hidden": "true" });
    swatch.style.background = color; // CSSOM, allowed under a strict style-src
    return h("span", {}, swatch, label);
  }));
}
