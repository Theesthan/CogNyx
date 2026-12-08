import type { ServedBy, TimelineRow } from "./types";

export interface Explanation {
  route: ServedBy;
  headline: string;
  sentence: string;
  totalCost: number;
  costComplete: boolean;
  discardedCost: number;
}

const HEADLINES: Record<ServedBy, string> = {
  cache_exact: "Cache hit",
  cache_semantic: "Cache hit",
  small_accepted: "Draft accepted",
  strong_escalated: "Escalated",
  strong_direct: "Direct",
  unserved: "Unserved",
};

// Same precedence as the gateway's summary (backend/app/analytics/summary.py _served_by).
function servedBy(rows: readonly TimelineRow[]): ServedBy {
  const ok = rows.filter((r) => r.status === "ok");
  const cache = ok.find((r) => r.role === "cache_exact" || r.role === "cache_semantic");
  if (cache) return cache.role as ServedBy;
  const roles = new Set(ok.map((r) => r.role));
  if (roles.has("small_draft")) return "small_accepted";
  if (roles.has("strong_escalated")) return "strong_escalated";
  if (roles.has("strong_direct")) return "strong_direct";
  return "unserved";
}

function sentenceFor(route: ServedBy, rows: readonly TimelineRow[]): string {
  const draft = rows.find((r) => r.role === "small_draft");
  switch (route) {
    case "cache_exact":
    case "cache_semantic":
      return "Served from the cache. No model was called.";
    case "small_accepted":
      return "The small-model draft passed the validators and the judge, so it was served.";
    case "strong_escalated":
      return `The small-model draft was ${draft?.status ?? "rejected"}, so it was discarded and the strong model answered.`;
    case "strong_direct":
      return "Sent straight to the strong model. No draft was attempted.";
    case "unserved": {
      const last = rows[rows.length - 1];
      return last
        ? `Not served. The last attempt ended ${last.status}, and the gateway returned a typed error.`
        : "No attempts are recorded for this request in your scope.";
    }
  }
}

export function explain(rows: readonly TimelineRow[]): Explanation {
  const route = servedBy(rows);
  const known = rows.filter((r) => r.cost_usd !== null);
  const discarded = rows.filter((r) => r.role === "small_draft" && r.status !== "ok");
  return {
    route,
    headline: HEADLINES[route],
    sentence: sentenceFor(route, rows),
    totalCost: known.reduce((sum, r) => sum + (r.cost_usd ?? 0), 0),
    costComplete: known.length === rows.length,
    discardedCost: discarded.reduce((sum, r) => sum + (r.cost_usd ?? 0), 0),
  };
}
