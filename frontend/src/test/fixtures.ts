// Test fixtures only. Shapes match the gateway's JSON; the values are made up for tests
// and never rendered outside them.
import type { CostDoc, RecentItem, Showcase, Summary, TraceDoc } from "../lib/types";

const rate = (numerator: number, denominator: number) => ({
  numerator,
  denominator,
  n: denominator,
  value: denominator ? numerator / denominator : null,
  ci_low: denominator ? 0.4 : null,
  ci_high: denominator ? 0.6 : null,
});

export const summary: Summary = {
  execution_mode: "replay",
  modes_present: { replay: 14 },
  time_range: { from: 1796675152, to: 1796675200, window_s: null, now: 1796687160 },
  sample_count: 14,
  n_requests: 12,
  usage_sources: { fixture: 14 },
  route_distribution: {
    counts: { cache_exact: 2, small_accepted: 5, strong_escalated: 2, strong_direct: 2, unserved: 1 },
    denominator: 12,
  },
  accepted_rate: rate(5, 7),
  escalated_rate: rate(2, 7),
  attempt_latency_ms: {
    small_draft: { n: 7, p50: 0.6, p95: 1.2, p99: 1.2, descriptive_only: true },
  },
  cost_coverage: {
    as_metered: { known: 0, denominator: 14, usage_source: "provider" },
    modeled: { known: 12, denominator: 14, usage_source: "tokenizer_estimate" },
  },
  quality: {
    labeled: 0,
    failed: 1,
    unlabeled: 11,
    denominator: 12,
    coverage: rate(1, 12),
    q: 0,
    note: "Failed and timed-out requests count as failures; unlabeled ones are excluded.",
  },
  failures: { unserved_requests: 1, by_last_status: { timeout: 1 }, denominator: 12 },
  notes: ["Replay rows exercise plumbing only: they are not model quality, latency or savings."],
  scope: "own_tenant",
};

const column = (name: "as_metered" | "modeled", known: number, spend: number | null) => ({
  name,
  usage_source: name === "as_metered" ? "provider" : "tokenizer_estimate",
  rows_total: 14,
  rows_known: known,
  rows_unknown: 14 - known,
  rows_unmetered: name === "as_metered" ? 14 : 0,
  rows_no_provider_spend: 0,
  attempt_spend_known_usd: spend,
  allocated_compute_known_usd: null,
  c_total_usd: null,
  harness_overhead_tokens: 0,
  harness_included: name === "as_metered",
});

export const cost: CostDoc = {
  reports: {
    replay: {
      mode: "replay",
      n_attempts: 14,
      n_requests: 12,
      price_table: { version: "2026-12-04", effective_date: "2026-12-04", source: "list prices" },
      columns: { as_metered: column("as_metered", 0, null), modeled: column("modeled", 12, 0.00042) },
      status_counts: { ok: 11, rejected: 2, timeout: 1 },
      notes: ["The two columns are never added or blended."],
    },
  },
  comparison: null,
  comparison_note: "Cost reduction needs a strong-only baseline ledger.",
};

export const recent: RecentItem[] = [
  {
    request_id: "req_esc0001",
    mode: "replay",
    last_status: "ok",
    finished: 1796675200,
    route: "strong_escalated",
    n_attempts: 2,
    duration_ms: 12.5,
  },
  {
    request_id: "req_dir0002",
    mode: "replay",
    last_status: "ok",
    finished: 1796675190,
    route: "strong_direct",
    n_attempts: 1,
    duration_ms: 3.1,
  },
];

export const trace: TraceDoc = {
  request_id: "req_esc0001",
  execution_mode: "replay",
  policy_version: "u0",
  inspector: {
    execution_mode: "replay",
    watermark: "REPLAY",
    end_to_end_ms: 12.5,
    note: "Durations are the ledger's recorded attempt start and finish times.",
    timeline: [
      {
        attempt_id: "att_1",
        role: "small_draft",
        model_id: "claude-haiku-5-5",
        status: "rejected",
        mode: "replay",
        usage_source: "fixture",
        offset_ms: 0,
        duration_ms: 4,
        input_tokens: 40,
        output_tokens: 20,
        harness_overhead_tokens: 0,
        cost_usd: 0.00004,
      },
      {
        attempt_id: "att_2",
        role: "strong_escalated",
        model_id: "claude-sonnet-5-5",
        status: "ok",
        mode: "replay",
        usage_source: "fixture",
        offset_ms: 4.5,
        duration_ms: 8,
        input_tokens: 40,
        output_tokens: 30,
        harness_overhead_tokens: 0,
        cost_usd: 0.0003,
      },
    ],
  },
};

export const showcase: Showcase = {
  generated_at: "2026-12-08T00:00:00Z",
  self_evaluation: {
    generated_at: "2026-12-07T17:03:53Z",
    git_commit: "93824666b1d0dfd70e9600139f03b0b47a96f783",
    manifest_sha256: "16729d348d5e8bee6cc1cdac01ac8354dec5a6c4f94386e5ba53af613836ae67",
    price_table_version: "2026-12-04",
  },
  gates: [
    {
      gate: "G1",
      measured: "52/52 tests",
      numerator: null,
      denominator: "tests",
      n: 52,
      ci_low: null,
      ci_high: null,
      mode: "replay",
      target: "all contract fixtures pass",
      verdict: "PASS",
      note: "",
    },
    {
      gate: "G5",
      measured: "modeled 0.112 [0.049,0.209]",
      numerator: null,
      denominator: "40 identical requests",
      n: 40,
      ci_low: 0.049,
      ci_high: 0.209,
      mode: "live",
      target: "modeled cost reduction >= 60%",
      verdict: "FAIL",
      note: "The columns are never blended.",
    },
    {
      gate: "G9",
      measured: "NO DATA",
      numerator: null,
      denominator: "-",
      n: 0,
      ci_low: null,
      ci_high: null,
      mode: "-",
      target: "P1 judge, drift, Pareto, ONNX",
      verdict: "NO DATA",
      note: "P1 is out of scope for this build",
    },
  ],
  workloads: [
    {
      id: "chat-caps",
      workload: "Chat mix",
      condition: "caps binding",
      mode: "live",
      n_requests: 40,
      quality: { small_only: null, strong_only: 0.75, cascade: 0.748 },
      routes: { cache: 0, accepted: 10, escalated: 0, direct: 24, unserved: 6 },
      g4: { retention: 0.997, loss_pp: 0.2, measured: "retention 0.997", verdict: "PASS" },
      g5: {
        reduction: 0.164,
        ci_low: 0.07,
        ci_high: 0.303,
        n: 34,
        measured: "modeled 0.164",
        verdict: "FAIL",
      },
      missing: ["No small-only ledger exists for the caps-binding chat mix."],
    },
  ],
};
