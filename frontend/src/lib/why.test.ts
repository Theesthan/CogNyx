import { describe, expect, it } from "vitest";
import { explain } from "./why";
import type { TimelineRow } from "./types";

function row(role: TimelineRow["role"], status: TimelineRow["status"], cost: number | null = 0.001) {
  return {
    attempt_id: `att_${role}`,
    role,
    model_id: role.startsWith("small") ? "claude-haiku-5-5" : "claude-sonnet-5-5",
    status,
    mode: "live",
    usage_source: "provider",
    offset_ms: 0,
    duration_ms: 10,
    input_tokens: 10,
    output_tokens: 5,
    harness_overhead_tokens: 0,
    cost_usd: cost,
  } as TimelineRow;
}

describe("explain: why one request went where it went", () => {
  it("names the escalation and says the rejected draft still cost money", () => {
    const e = explain([row("small_draft", "rejected", 0.00041), row("strong_escalated", "ok", 0.0029)]);
    expect(e.route).toBe("strong_escalated");
    expect(e.headline).toBe("Escalated");
    expect(e.sentence).toMatch(/draft was rejected/i);
    expect(e.sentence).toMatch(/discarded/i);
    expect(e.discardedCost).toBeCloseTo(0.00041);
  });

  it("explains an accepted draft", () => {
    const e = explain([row("small_draft", "ok")]);
    expect(e.route).toBe("small_accepted");
    expect(e.sentence).toMatch(/passed/i);
  });

  it("explains a cache hit", () => {
    expect(explain([row("cache_exact", "ok", 0)]).route).toBe("cache_exact");
  });

  it("does not invent a reason for a direct route", () => {
    const e = explain([row("strong_direct", "ok")]);
    expect(e.route).toBe("strong_direct");
    expect(e.sentence).not.toMatch(/because/i);
  });

  it("calls a request with no ok attempt unserved and names the last status", () => {
    const e = explain([row("strong_direct", "timeout")]);
    expect(e.route).toBe("unserved");
    expect(e.sentence).toMatch(/timeout/);
  });

  it("sums known cost and flags unknown cost instead of zeroing it", () => {
    const e = explain([row("small_draft", "rejected", 0.001), row("strong_escalated", "ok", null)]);
    expect(e.totalCost).toBeCloseTo(0.001);
    expect(e.costComplete).toBe(false);
  });

  it("handles an empty trace", () => {
    expect(explain([]).route).toBe("unserved");
  });
});
