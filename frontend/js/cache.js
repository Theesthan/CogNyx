import { h, setPanel, empty } from "./dom.js";
import { rateBar } from "./charts.js";
import { num } from "./format.js";

// Prompt-cache diagnosis. The measured lever: a controlled study of long-horizon agentic
// tasks put prompt caching at 41 to 80% of API cost, far above model routing, and it costs
// no quality because the model and the tokens are identical. The failure is silent, so the
// panel's job is to make a broken cache impossible to miss.

function tile(k, v, d) {
  return h("div", { class: "tile" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v),
    h("div", { class: "d" }, d));
}

function usd(value) {
  return value === null || value === undefined ? "unknown" : `$${value.toFixed(4)}`;
}

function hitTile(rate) {
  // No denominator means no gauge. A 0% drawn over an empty sample would read as a finding.
  if (!rate || !rate.denominator) {
    return tile("Cache hit rate", "n/a", "no input tokens seen yet: no gauge is drawn");
  }
  return h("div", { class: "tile" },
    h("div", { class: "k" }, "Cache hit rate"),
    h("div", { class: "v" }, num(rate.value, 3)),
    rateBar(rate, "cache hit rate"),
    // Plain numerator/denominator: this rate has no interval, and printing "CI n/a to n/a"
    // would be noise dressed as rigour.
    h("div", { class: "d" },
      `${rate.numerator.toLocaleString()} of ${rate.denominator.toLocaleString()} input tokens served from cache`));
}

function invalidatorRow(hit) {
  const where = hit.first_difference_at === null
    ? "prefixes diverge beyond the retained window"
    : `prefixes diverge at character ${hit.first_difference_at}`;
  const cost = `${hit.wasted_input_tokens.toLocaleString()} input tokens re-sent uncached`;
  const text = hit.excerpt_a === null
    ? h("div", { class: "d" }, "text withheld: add reveal=true to see the differing value")
    : h("div", { class: "d" },
        h("code", {}, hit.excerpt_a), " vs ", h("code", {}, hit.excerpt_b));
  return h("li", { class: "invalidator" },
    h("div", { class: "k" }, `${hit.model_id}: ${hit.request_ids.join(" vs ")}`),
    h("div", { class: "v" }, where),
    h("div", { class: "d" }, cost),
    text);
}

export function renderCache(doc) {
  if (!doc.enabled) {
    setPanel("panel-cache", empty("Cache diagnosis is turned off (COGNYX_CACHE_DIAGNOSTICS=off)."));
    return;
  }
  const report = doc.report;
  if (!report.n) {
    setPanel("panel-cache", empty(
      "No provider calls observed yet, so there is no hit rate. Nothing is shown rather than a zero."));
    return;
  }
  const tiles = h("div", { class: "tiles" },
    hitTile(report.hit_rate),
    tile("Observed calls", String(report.n), "bounded in-memory ring, newest kept"),
    tile("Modeled saving", usd(report.modeled_savings_usd),
      "published rates, not billed amounts; unknown when a model has no published read rate"));

  const children = [tiles];
  if (doc.invalidators.length) {
    children.push(h("h3", {}, "Prefixes that varied and cached nothing"),
      h("p", { class: "muted" },
        "Each pair is the same prompt but for one changing value. That voids the cached prefix, nothing errors, and the bill stays high. Worst first."),
      h("ul", { class: "invalidators" }, ...doc.invalidators.map(invalidatorRow)));
  } else {
    children.push(h("p", { class: "muted" },
      "No varying prefixes found. A low hit rate with stable prefixes is a different problem: a prefix below the minimum cacheable size, or an expired TTL."));
  }
  children.push(h("p", { class: "muted" }, doc.retention));
  setPanel("panel-cache", ...children);
}

export function renderCacheUnavailable(message) {
  setPanel("panel-cache", empty(message));
}
