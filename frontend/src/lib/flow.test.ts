import { describe, expect, it } from "vitest";
import { flowFromRoutes, flowFromSummary, lineWidth, scaleUnit } from "./flow";
import type { Rate, Summary } from "./types";

const rate = (numerator: number, denominator: number): Rate => ({
  numerator,
  denominator,
  n: denominator,
  value: denominator ? numerator / denominator : null,
  ci_low: null,
  ci_high: null,
});

function summary(counts: Summary["route_distribution"]["counts"], drafted: number, n: number) {
  return {
    sample_count: n,
    n_requests: n,
    route_distribution: { counts, denominator: n },
    accepted_rate: rate(counts.small_accepted ?? 0, drafted),
  } as unknown as Summary;
}

describe("flowFromSummary", () => {
  it("splits traffic into the four lines and their stations", () => {
    const f = flowFromSummary(
      summary(
        { cache_exact: 61, small_accepted: 198, strong_escalated: 27, strong_direct: 122, unserved: 4 },
        225,
        412,
      ),
    );
    expect(f).toEqual({
      total: 412,
      cache: 61,
      drafted: 225,
      accepted: 198,
      escalated: 27,
      direct: 126,
      strongServed: 149,
      served: 408,
      unserved: 4,
    });
  });

  it("counts semantic and exact cache hits on one cache line", () => {
    const f = flowFromSummary(summary({ cache_exact: 2, cache_semantic: 3, strong_direct: 5 }, 0, 10));
    expect(f?.cache).toBe(5);
    expect(f?.direct).toBe(5);
  });

  it("returns null on an empty sample so no diagram is drawn over nothing", () => {
    expect(flowFromSummary(summary({}, 0, 0))).toBeNull();
  });

  it("never draws a negative line when the counts disagree", () => {
    const f = flowFromSummary(summary({ cache_exact: 3, strong_direct: 1 }, 5, 4));
    expect(f?.direct).toBe(0);
  });
});

describe("flowFromRoutes (measured workloads)", () => {
  it("rebuilds the same flow from a showcase row", () => {
    const f = flowFromRoutes({ cache: 0, accepted: 38, escalated: 2, direct: 0, unserved: 0 });
    expect(f).toMatchObject({ total: 40, drafted: 40, accepted: 38, escalated: 2, served: 40 });
  });

  it("puts no unserved request on the draft line: the eval ledgers do not say which line it rode", () => {
    const f = flowFromRoutes({ cache: 0, accepted: 24, escalated: 15, direct: 0, unserved: 1 });
    expect(f).toMatchObject({ total: 40, drafted: 39, direct: 0, served: 39, unserved: 1 });
  });
});

describe("scaleUnit", () => {
  it("picks the largest 1, 2 or 5 step at most half the total", () => {
    expect([320, 40, 12, 3, 1, 0].map(scaleUnit)).toEqual([100, 20, 5, 1, 1, 1]);
  });
});

describe("lineWidth", () => {
  it("is zero for an empty line and visible for a tiny one", () => {
    expect(lineWidth(0, 412)).toBe(0);
    expect(lineWidth(1, 412)).toBeGreaterThanOrEqual(3);
  });

  it("scales with traffic up to the trunk width", () => {
    expect(lineWidth(412, 412, 44)).toBe(44);
    expect(lineWidth(206, 412, 44)).toBe(22);
  });
});
