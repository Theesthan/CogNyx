"""The cost and quality report (PRD section 5, J05; ADR 0001).

Every cost output has TWO columns and no blended number:

- ``as_metered``: the provider's own reported cost, harness preamble included
  (``usage_source=provider``). For the Claude CLI that is ``total_cost_usd`` and it is
  inflated by about 19.6k preamble tokens per call that have nothing to do with the request.
- ``modeled``: published per-token prices applied to the request's own tokens, harness
  preamble EXCLUDED (``usage_source=tokenizer_estimate``).

Neither is presented as the other. Execution modes are never mixed in one number. An unknown
cost stays ``None``: it is never 0.0, and one unknown poisons the total it belongs to.

All functions here are pure: no I/O, no model, no network.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from app.analytics.stats import bootstrap_ci
from app.schemas import AttemptRecord, ExecutionMode

ColumnName = Literal["as_metered", "modeled"]
CACHE_ROLES = frozenset({"cache_exact", "cache_semantic"})


# --- prices ------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    # Listed for completeness (PRD J05). The modeled column never uses it: the CLI measured
    # cache_read_input_tokens = 0 on every call (ADR 0001), so no request token is cached.
    cached_input_per_mtok: float | None = None


@dataclass(frozen=True)
class PriceTable:
    version: str
    effective_date: str
    source: str
    models: Mapping[str, ModelPrice]

    def cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float | None:
        price = self.models.get(model_id)
        if price is None:
            return None
        return (
            input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok
        ) / 1_000_000


DEFAULT_PRICE_TABLE = PriceTable(
    version="2026-12-04",
    effective_date="2026-12-04",
    source=(
        "Anthropic first-party list prices as cached in the claude-api skill on 2026-11-03. "
        "A billing estimate, not invoice data. The haiku price applies to prompts up to 100K "
        "tokens."
    ),
    models={
        "claude-haiku-5-5": ModelPrice(0.10, 0.50, None),
        "claude-sonnet-5-5": ModelPrice(2.00, 10.00, 0.10),
    },
)


# --- local compute -----------------------------------------------------------


@dataclass(frozen=True)
class LocalComputeAssumptions:
    """Required, no defaults: a local-compute cost is meaningless without stated assumptions."""

    hardware_cost_usd: float
    lifetime_hours: float
    watts: float
    usd_per_kwh: float


def local_compute_cost(seconds: float, a: LocalComputeAssumptions) -> float:
    hours = seconds / 3600.0
    return hours * (a.hardware_cost_usd / a.lifetime_hours + a.watts / 1000.0 * a.usd_per_kwh)


@dataclass(frozen=True)
class ComputeCharge:
    """Cache, embedding, NLI, router, judge or index compute allocated to one request."""

    request_id: str
    component: str
    usd: float | None
    seconds: float | None


# --- per attempt -------------------------------------------------------------

_Kind = Literal["known", "unknown", "unmetered", "no_spend"]


def _attempt_cost(
    r: AttemptRecord, column: ColumnName, table: PriceTable
) -> tuple[float | None, _Kind]:
    if r.role in CACHE_ROLES:
        # A cache hit calls no model. Its embedding/NLI compute arrives as ComputeCharge.
        return 0.0, "no_spend"
    if column == "as_metered":
        if r.usage_source != "provider":
            return None, "unmetered"
        return (r.cost_usd, "known") if r.cost_usd is not None else (None, "unknown")
    if r.price_table_version != table.version:
        return None, "unknown"
    if r.input_tokens is None or r.output_tokens is None:
        return None, "unknown"
    priced = table.cost(r.model_id, r.input_tokens, r.output_tokens)
    return (priced, "known") if priced is not None else (None, "unknown")


# --- the column and the report -----------------------------------------------


@dataclass(frozen=True)
class CostColumn:
    name: ColumnName
    usage_source: str
    harness_included: bool
    rows_total: int
    rows_known: int
    rows_unknown: int
    rows_unmetered: int
    rows_no_provider_spend: int
    attempt_spend_known_usd: float | None
    allocated_compute_known_usd: float | None
    compute_unknown: int
    harness_overhead_tokens: int
    c_total_usd: float | None


@dataclass(frozen=True)
class CostReport:
    mode: ExecutionMode | None
    n_attempts: int
    n_requests: int
    price_table_version: str
    price_table_effective_date: str
    price_table_source: str
    as_metered: CostColumn
    modeled: CostColumn
    seconds_by_component: Mapping[str, float]
    usd_by_component: Mapping[str, float]
    status_counts: Mapping[str, int]

    def to_dict(self) -> dict[str, object]:
        """Two named columns and nothing that sums them."""
        return {
            "mode": self.mode,
            "n_attempts": self.n_attempts,
            "n_requests": self.n_requests,
            "price_table": {
                "version": self.price_table_version,
                "effective_date": self.price_table_effective_date,
                "source": self.price_table_source,
            },
            "columns": {
                "as_metered": asdict(self.as_metered),
                "modeled": asdict(self.modeled),
            },
            "local_compute": {
                "seconds_by_component": dict(self.seconds_by_component),
                "usd_by_component": dict(self.usd_by_component),
                "note": (
                    "Local compute is hardware time under stated amortization assumptions, "
                    "reported separate from API spend. A zero here is not a claim of free "
                    "inference."
                ),
            },
            "status_counts": dict(self.status_counts),
            "notes": [
                "as_metered includes the CLI harness preamble (ADR 0001); modeled excludes it.",
                "The two columns are never added or blended.",
            ],
        }


def _column(
    name: ColumnName,
    rows: Sequence[AttemptRecord],
    charges: Sequence[ComputeCharge],
    table: PriceTable,
) -> CostColumn:
    known_sum = 0.0
    n_known = n_unknown = n_unmetered = n_nospend = 0
    for r in rows:
        value, kind = _attempt_cost(r, name, table)
        if kind == "known" and value is not None:
            known_sum += value
            n_known += 1
        elif kind == "no_spend":
            n_nospend += 1
        else:
            n_unknown += 1
            n_unmetered += kind == "unmetered"
    compute_known = [c.usd for c in charges if c.usd is not None]
    compute_unknown = len(charges) - len(compute_known)
    complete = bool(rows) and n_unknown == 0 and compute_unknown == 0
    compute_sum = sum(compute_known)
    return CostColumn(
        name=name,
        usage_source="provider" if name == "as_metered" else "tokenizer_estimate",
        harness_included=name == "as_metered",
        rows_total=len(rows),
        rows_known=n_known,
        rows_unknown=n_unknown,
        rows_unmetered=n_unmetered,
        rows_no_provider_spend=n_nospend,
        # Only rows that were actually costed count: cache-only rows must not read as "$0 spent".
        attempt_spend_known_usd=known_sum if n_known > 0 else None,
        allocated_compute_known_usd=compute_sum if compute_known else None,
        compute_unknown=compute_unknown,
        harness_overhead_tokens=sum(r.harness_overhead_tokens for r in rows),
        c_total_usd=(known_sum + compute_sum) if complete else None,
    )


def build_cost_report(
    rows: Sequence[AttemptRecord],
    table: PriceTable = DEFAULT_PRICE_TABLE,
    compute: Sequence[ComputeCharge] = (),
) -> CostReport:
    modes = {r.mode for r in rows}
    if len(modes) > 1:
        msg = f"refusing to mix execution modes in one cost report: {sorted(modes)}"
        raise ValueError(msg)
    seconds: dict[str, float] = defaultdict(float)
    usd: dict[str, float] = defaultdict(float)
    for c in compute:
        if c.seconds is not None:
            seconds[c.component] += c.seconds
        if c.usd is not None:
            usd[c.component] += c.usd
    statuses: dict[str, int] = defaultdict(int)
    for r in rows:
        statuses[r.status] += 1
    return CostReport(
        mode=next(iter(modes)) if modes else None,
        n_attempts=len(rows),
        n_requests=len({r.request_id for r in rows}),
        price_table_version=table.version,
        price_table_effective_date=table.effective_date,
        price_table_source=table.source,
        as_metered=_column("as_metered", rows, compute, table),
        modeled=_column("modeled", rows, compute, table),
        seconds_by_component=dict(seconds),
        usd_by_component=dict(usd),
        status_counts=dict(statuses),
    )


def cost_reports_by_mode(
    rows: Iterable[AttemptRecord],
    table: PriceTable = DEFAULT_PRICE_TABLE,
    compute: Sequence[ComputeCharge] = (),
) -> dict[str, CostReport]:
    grouped: dict[str, list[AttemptRecord]] = defaultdict(list)
    for r in rows:
        grouped[r.mode].append(r)
    return {mode: build_cost_report(rs, table, compute) for mode, rs in grouped.items()}


# --- per request, reduction --------------------------------------------------


def per_request_costs(
    rows: Iterable[AttemptRecord],
    column: ColumnName,
    table: PriceTable = DEFAULT_PRICE_TABLE,
    compute: Sequence[ComputeCharge] = (),
) -> dict[str, float | None]:
    """C_total per request. None if any of its attempts or compute charges is unknown."""
    totals: dict[str, float | None] = {}
    for r in rows:
        value, _ = _attempt_cost(r, column, table)
        prev = totals.get(r.request_id, 0.0)
        totals[r.request_id] = None if value is None or prev is None else prev + value
    for c in compute:
        if c.request_id not in totals:
            continue
        prev = totals[c.request_id]
        totals[c.request_id] = None if c.usd is None or prev is None else prev + c.usd
    return totals


@dataclass(frozen=True)
class CostReduction:
    column: ColumnName
    mode: ExecutionMode | None
    n_eligible: int
    n_missing_counterfactual: int
    n_unknown_cost: int
    cognyx_total_usd: float | None
    baseline_total_usd: float | None
    reduction: float | None
    ci_low: float | None
    ci_high: float | None


def _single_mode(rows: Sequence[AttemptRecord]) -> ExecutionMode | None:
    modes = {r.mode for r in rows}
    if len(modes) > 1:
        msg = f"mixed execution modes in one arm: {sorted(modes)}"
        raise ValueError(msg)
    return next(iter(modes)) if modes else None


def cost_reduction(
    cognyx: Sequence[AttemptRecord],
    baseline: Sequence[AttemptRecord],
    column: ColumnName,
    *,
    table: PriceTable = DEFAULT_PRICE_TABLE,
    compute_cognyx: Sequence[ComputeCharge] = (),
    compute_baseline: Sequence[ComputeCharge] = (),
    seed: int,
) -> CostReduction:
    """1 - sum(C_cognyx) / sum(C_strong_baseline) over IDENTICAL requests only.

    A request missing from either arm is a missing counterfactual: counted, never imputed.
    A request with an unknown cost on either side is excluded and counted, never zeroed.
    """
    m_c, m_b = _single_mode(cognyx), _single_mode(baseline)
    if m_c and m_b and m_c != m_b:
        msg = f"cognyx arm is {m_c} but baseline arm is {m_b}: not comparable"
        raise ValueError(msg)
    c_costs = per_request_costs(cognyx, column, table, compute_cognyx)
    b_costs = per_request_costs(baseline, column, table, compute_baseline)
    common = sorted(set(c_costs) & set(b_costs))
    missing = len(set(c_costs) ^ set(b_costs))
    pairs: list[tuple[float, float]] = []
    unknown = 0
    for rid in common:
        c, b = c_costs[rid], b_costs[rid]
        if c is None or b is None:
            unknown += 1
        else:
            pairs.append((c, b))
    mode = m_c or m_b
    if not pairs:
        return CostReduction(column, mode, 0, missing, unknown, None, None, None, None, None)
    c_total = sum(c for c, _ in pairs)
    b_total = sum(b for _, b in pairs)
    reduction = 1 - c_total / b_total if b_total > 0 else None

    def stat(idx: Sequence[float]) -> float:
        cs = sum(pairs[int(i)][0] for i in idx)
        bs = sum(pairs[int(i)][1] for i in idx)
        return 1 - cs / bs if bs > 0 else 0.0

    ci = bootstrap_ci([float(i) for i in range(len(pairs))], stat, seed=seed)
    return CostReduction(
        column=column,
        mode=mode,
        n_eligible=len(pairs),
        n_missing_counterfactual=missing,
        n_unknown_cost=unknown,
        cognyx_total_usd=c_total,
        baseline_total_usd=b_total,
        reduction=reduction,
        ci_low=ci[0] if ci and reduction is not None else None,
        ci_high=ci[1] if ci and reduction is not None else None,
    )


# --- quality -----------------------------------------------------------------


@dataclass(frozen=True)
class QualityComparison:
    n_paired: int
    n_unlabeled: int
    n_failed_cognyx: int
    n_failed_strong: int
    q_cognyx: float | None
    q_strong: float | None
    retention: float | None
    retention_ci_low: float | None
    retention_ci_high: float | None
    absolute_loss_pp: float | None
    loss_ci_low_pp: float | None
    loss_ci_high_pp: float | None


def _scores(
    rows: Sequence[AttemptRecord], labels: Mapping[str, float]
) -> tuple[dict[str, float | None], int]:
    """Per request quality. Never served means failure (0.0) whatever the labels say."""
    served: dict[str, bool] = defaultdict(bool)
    for r in rows:
        served[r.request_id] = served[r.request_id] or r.status == "ok"
    out: dict[str, float | None] = {}
    failed = 0
    for rid, ok in served.items():
        if not ok:
            out[rid] = 0.0
            failed += 1
        else:
            out[rid] = labels.get(rid)
    return out, failed


def quality_comparison(
    cognyx: Sequence[AttemptRecord],
    strong: Sequence[AttemptRecord],
    labels_cognyx: Mapping[str, float],
    labels_strong: Mapping[str, float],
    *,
    seed: int,
) -> QualityComparison:
    """Q_cognyx / Q_strong and absolute loss in percentage points, paired by request.

    Failed and timed-out requests count as failures. A served request with no label is
    excluded and counted, never assumed correct. CIs are paired bootstrap, 95%.
    """
    sc, fc = _scores(cognyx, labels_cognyx)
    ss, fs = _scores(strong, labels_strong)
    common = sorted(set(sc) & set(ss))
    pairs: list[tuple[float, float]] = []
    unlabeled = 0
    for rid in common:
        a, b = sc[rid], ss[rid]
        if a is None or b is None:
            unlabeled += 1
        else:
            pairs.append((a, b))
    if not pairs:
        return QualityComparison(
            0, unlabeled, fc, fs, None, None, None, None, None, None, None, None
        )
    q_c = sum(a for a, _ in pairs) / len(pairs)
    q_s = sum(b for _, b in pairs) / len(pairs)
    idx = [float(i) for i in range(len(pairs))]

    def retention_stat(sel: Sequence[float]) -> float:
        qc = sum(pairs[int(i)][0] for i in sel)
        qs = sum(pairs[int(i)][1] for i in sel)
        return qc / qs if qs > 0 else 0.0

    def loss_stat(sel: Sequence[float]) -> float:
        return 100.0 * sum(pairs[int(i)][1] - pairs[int(i)][0] for i in sel) / len(sel)

    ret_ci = bootstrap_ci(idx, retention_stat, seed=seed) if q_s > 0 else None
    loss_ci = bootstrap_ci(idx, loss_stat, seed=seed)
    return QualityComparison(
        n_paired=len(pairs),
        n_unlabeled=unlabeled,
        n_failed_cognyx=fc,
        n_failed_strong=fs,
        q_cognyx=q_c,
        q_strong=q_s,
        retention=q_c / q_s if q_s > 0 else None,
        retention_ci_low=ret_ci[0] if ret_ci else None,
        retention_ci_high=ret_ci[1] if ret_ci else None,
        absolute_loss_pp=(q_s - q_c) * 100.0,
        loss_ci_low_pp=loss_ci[0] if loss_ci else None,
        loss_ci_high_pp=loss_ci[1] if loss_ci else None,
    )
