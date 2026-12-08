// Shapes of the gateway's JSON endpoints (backend/app/api/admin.py) and of
// reports/showcase.json. Every number that can be missing is typed nullable: a missing
// value is rendered as a word, never as zero.

export type ExecutionMode = "live" | "replay";
export type AttemptRole =
  | "small_draft"
  | "strong_direct"
  | "strong_escalated"
  | "cache_exact"
  | "cache_semantic";
export type AttemptStatus = "ok" | "rejected" | "error" | "timeout" | "cancelled";
export type ServedBy =
  | "cache_exact"
  | "cache_semantic"
  | "small_accepted"
  | "strong_escalated"
  | "strong_direct"
  | "unserved";

export interface Rate {
  numerator: number;
  denominator: number;
  n: number;
  value: number | null;
  ci_low: number | null;
  ci_high: number | null;
}

export interface Quantiles {
  n: number;
  p50: number | null;
  p95: number | null;
  p99: number | null;
  descriptive_only: boolean;
}

export interface Summary {
  execution_mode: ExecutionMode | null;
  modes_present: Record<string, number>;
  time_range: { from: number | null; to: number | null; window_s: number | null; now: number };
  sample_count: number;
  n_requests: number;
  usage_sources: Record<string, number>;
  route_distribution: { counts: Partial<Record<ServedBy, number>>; denominator: number };
  accepted_rate: Rate;
  escalated_rate: Rate;
  attempt_latency_ms: Record<string, Quantiles>;
  cost_coverage: {
    as_metered: { known: number; denominator: number; usage_source: string };
    modeled: { known: number; denominator: number; usage_source: string };
  };
  quality: {
    labeled: number;
    failed: number;
    unlabeled: number;
    denominator: number;
    coverage: Rate;
    q: number | null;
    note: string;
  };
  failures: { unserved_requests: number; by_last_status: Record<string, number>; denominator: number };
  notes: string[];
  scope: "own_tenant" | "all_tenants";
}

export interface CostColumn {
  name: "as_metered" | "modeled";
  usage_source: string;
  rows_total: number;
  rows_known: number;
  rows_unknown: number;
  rows_unmetered: number;
  rows_no_provider_spend: number;
  attempt_spend_known_usd: number | null;
  allocated_compute_known_usd: number | null;
  c_total_usd: number | null;
  harness_overhead_tokens: number;
  harness_included: boolean;
}

export interface CacheInvalidator {
  model_id: string;
  request_ids: string[];
  first_difference_at: number | null;
  wasted_input_tokens: number;
  excerpt_a: string | null;
  excerpt_b: string | null;
}

export interface CacheDoc {
  enabled: boolean;
  report: { n: number; hit_rate: Rate | null; modeled_savings_usd: number | null };
  invalidators: CacheInvalidator[];
  retention: string;
}

export interface CostReport {
  mode: ExecutionMode;
  n_attempts: number;
  n_requests: number;
  price_table: { version: string; effective_date: string; source: string };
  columns: { as_metered: CostColumn; modeled: CostColumn };
  status_counts: Record<string, number>;
  notes: string[];
}

export interface CostDoc {
  reports: Partial<Record<ExecutionMode, CostReport>>;
  comparison: null;
  comparison_note: string;
}

export interface RecentItem {
  request_id: string;
  mode: ExecutionMode;
  last_status: AttemptStatus;
  finished: number;
  route?: ServedBy;
  n_attempts?: number;
  duration_ms?: number;
}

export interface TimelineRow {
  attempt_id: string;
  role: AttemptRole;
  model_id: string;
  status: AttemptStatus;
  mode: ExecutionMode;
  usage_source: string;
  offset_ms: number;
  duration_ms: number;
  input_tokens: number | null;
  output_tokens: number | null;
  harness_overhead_tokens: number;
  cost_usd: number | null;
}

export interface TraceDoc {
  request_id: string;
  execution_mode: ExecutionMode;
  policy_version: string;
  inspector: {
    execution_mode: ExecutionMode | null;
    watermark: string;
    timeline: TimelineRow[];
    end_to_end_ms: number;
    note: string;
  };
}

export type Verdict = "PASS" | "FAIL" | "NO DATA";

export interface GateRow {
  gate: string;
  measured: string;
  numerator: number | null;
  denominator: string;
  n: number;
  ci_low: number | null;
  ci_high: number | null;
  mode: string;
  target: string;
  verdict: Verdict;
  note: string;
}

export interface WorkloadRow {
  id: string;
  workload: string;
  condition: string;
  mode: string;
  n_requests: number;
  quality: { small_only: number | null; strong_only: number | null; cascade: number | null };
  routes: { cache: number; accepted: number; escalated: number; direct: number; unserved: number };
  g4: { retention: number | null; loss_pp: number | null; measured: string; verdict: Verdict };
  g5: {
    reduction: number | null;
    ci_low: number | null;
    ci_high: number | null;
    n: number;
    measured: string;
    verdict: Verdict;
  };
  missing: string[];
}

export interface Showcase {
  generated_at: string;
  self_evaluation: {
    generated_at: string;
    git_commit: string;
    manifest_sha256: string;
    price_table_version: string;
  };
  gates: GateRow[];
  workloads: WorkloadRow[];
}
