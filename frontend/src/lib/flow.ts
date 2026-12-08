import type { Summary, WorkloadRow } from "./types";

// The route map's numbers. One request rides exactly one line from REQUEST IN:
// the cache line, the draft line (which splits at the validators into accepted and
// escalation), or the direct line to the strong model.
export interface Flow {
  total: number;
  cache: number;
  drafted: number;
  accepted: number;
  escalated: number;
  direct: number;
  strongServed: number;
  served: number;
  unserved: number;
}

const nonNeg = (v: number): number => Math.max(0, v);

export function flowFromSummary(s: Summary): Flow | null {
  if (!s.sample_count || !s.n_requests) return null;
  const c = s.route_distribution.counts;
  const total = s.n_requests;
  const cache = (c.cache_exact ?? 0) + (c.cache_semantic ?? 0);
  const drafted = s.accepted_rate.denominator;
  const accepted = c.small_accepted ?? 0;
  const escalated = c.strong_escalated ?? 0;
  const strongServed = escalated + (c.strong_direct ?? 0);
  const unserved = c.unserved ?? 0;
  return {
    total,
    cache,
    drafted,
    accepted,
    escalated,
    direct: nonNeg(total - cache - drafted),
    strongServed,
    served: nonNeg(total - unserved),
    unserved,
  };
}

// A measured workload from reports/showcase.json. Its rows say who served each request,
// not which line an unserved one rode, so unserved requests sit on no line: the map counts
// them at UNSERVED and its caption says so.
export function flowFromRoutes(r: WorkloadRow["routes"]): Flow {
  const total = r.cache + r.accepted + r.escalated + r.direct + r.unserved;
  return {
    total,
    cache: r.cache,
    drafted: r.accepted + r.escalated,
    accepted: r.accepted,
    escalated: r.escalated,
    direct: r.direct,
    strongServed: r.escalated + r.direct,
    served: nonNeg(total - r.unserved),
    unserved: r.unserved,
  };
}

// The scale key's unit: the largest 1, 2 or 5 step that is at most half the traffic, so the
// key's bar is always thinner than the trunk it explains.
export function scaleUnit(total: number): number {
  const half = total / 2;
  if (half < 1) return 1;
  const p = 10 ** Math.floor(Math.log10(half));
  return [5, 2, 1].map((m) => m * p).find((u) => u <= half) ?? 1;
}

// Stroke width for a line carrying `n` of `total` requests. Zero traffic draws no line;
// any traffic at all stays visible.
export function lineWidth(n: number, total: number, trunk = 44): number {
  if (n <= 0 || total <= 0) return 0;
  return Math.max(3, Math.round((trunk * n) / total * 10) / 10);
}
