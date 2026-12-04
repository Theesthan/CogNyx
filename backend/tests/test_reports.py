"""The two-column cost report (ADR 0001) and the C_total / cost reduction / quality math
(PRD section 5, J05). Written before the implementation.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.analytics.reports import (
    DEFAULT_PRICE_TABLE,
    ComputeCharge,
    LocalComputeAssumptions,
    build_cost_report,
    cost_reduction,
    cost_reports_by_mode,
    local_compute_cost,
    per_request_costs,
    quality_comparison,
)
from app.schemas import AttemptRecord

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"


def row(**kw: Any) -> AttemptRecord:
    base: dict[str, Any] = {
        "attempt_id": f"a{kw.pop('n', 1)}",
        "request_id": "r1",
        "tenant_scope": "t",
        "mode": "live",
        "role": "strong_direct",
        "model_id": SONNET,
        "provider": "claude_cli",
        "input_tokens": 100,
        "output_tokens": 50,
        "harness_overhead_tokens": 19_600,
        "usage_source": "provider",
        "price_table_version": DEFAULT_PRICE_TABLE.version,
        "actual_or_estimated": "actual",
        "cost_usd": 0.098,
        "started": 1.0,
        "finished": 2.0,
        "status": "ok",
    }
    base.update(kw)
    return AttemptRecord(**base)


# --- the two columns ---------------------------------------------------------


def test_two_columns_are_distinct_and_labeled() -> None:
    report = build_cost_report([row()])
    metered, modeled = report.as_metered, report.modeled

    assert metered.usage_source == "provider"
    assert metered.harness_included is True
    assert metered.c_total_usd == pytest.approx(0.098)

    assert modeled.usage_source == "tokenizer_estimate"
    assert modeled.harness_included is False
    # 100 in * $2/M + 50 out * $10/M, harness preamble excluded
    assert modeled.c_total_usd == pytest.approx(100 * 2 / 1e6 + 50 * 10 / 1e6)

    assert metered.c_total_usd != modeled.c_total_usd
    assert metered.harness_overhead_tokens == 19_600
    assert modeled.harness_overhead_tokens == 19_600  # reported, but never priced


def test_report_never_publishes_a_blended_number() -> None:
    doc = build_cost_report([row()]).to_dict()
    assert set(doc["columns"]) == {"as_metered", "modeled"}
    forbidden = {"blended", "total_usd", "combined", "cost_usd", "c_total_usd_blended"}
    assert forbidden.isdisjoint(doc)
    assert "c_total_usd" not in doc  # only inside a named column
    json.dumps(doc)  # serializable


def test_unknown_cost_stays_none_and_is_never_zero() -> None:
    rows = [row(n=1), row(n=2, cost_usd=None, actual_or_estimated="estimated")]
    col = build_cost_report(rows).as_metered
    assert col.rows_unknown == 1
    assert col.attempt_spend_known_usd == pytest.approx(0.098)
    assert col.c_total_usd is None  # an incomplete total is not a total


def test_every_attempt_costs_rejected_drafts_retries_and_cancellations() -> None:
    rows = [
        row(n=1, role="small_draft", model_id=HAIKU, status="rejected", cost_usd=0.004),
        row(n=2, role="strong_escalated", status="ok", cost_usd=0.098),
        row(n=3, role="strong_direct", status="cancelled", cost_usd=0.010),
        row(n=4, role="strong_direct", status="timeout", cost_usd=0.020),
    ]
    col = build_cost_report(rows).as_metered
    assert col.rows_total == 4
    assert col.c_total_usd == pytest.approx(0.004 + 0.098 + 0.010 + 0.020)


def test_replay_rows_are_not_metered_but_are_modeled_and_labeled_replay() -> None:
    rows = [row(mode="replay", usage_source="fixture", cost_usd=None, harness_overhead_tokens=0)]
    report = build_cost_report(rows)
    assert report.mode == "replay"
    assert report.as_metered.c_total_usd is None
    assert report.as_metered.attempt_spend_known_usd is None
    assert report.as_metered.rows_unmetered == 1
    assert report.modeled.c_total_usd is not None


def test_modes_are_never_mixed_in_one_number() -> None:
    rows = [row(n=1), row(n=2, mode="replay", usage_source="fixture", cost_usd=None)]
    with pytest.raises(ValueError, match="mode"):
        build_cost_report(rows)
    by_mode = cost_reports_by_mode(rows)
    assert set(by_mode) == {"live", "replay"}
    assert by_mode["live"].n_attempts == 1 and by_mode["replay"].n_attempts == 1


def test_price_table_version_mismatch_is_not_priced() -> None:
    rows = [row(price_table_version="1999-01-01")]
    col = build_cost_report(rows).modeled
    assert col.rows_unknown == 1
    assert col.c_total_usd is None


def test_model_missing_from_price_table_is_unknown() -> None:
    col = build_cost_report([row(model_id="mystery-model")]).modeled
    assert col.rows_unknown == 1 and col.c_total_usd is None


def test_cache_rows_have_no_provider_spend_and_are_flagged_not_hidden() -> None:
    rows = [
        row(
            role="cache_exact",
            model_id="cache",
            input_tokens=None,
            output_tokens=None,
            usage_source="unknown",
            cost_usd=None,
            harness_overhead_tokens=0,
        )
    ]
    report = build_cost_report(rows)
    assert report.modeled.rows_no_provider_spend == 1
    assert report.modeled.c_total_usd == 0.0
    # nothing was costed, so no "known spend" figure: it must not read as a measured $0
    assert report.modeled.attempt_spend_known_usd is None
    assert report.as_metered.rows_no_provider_spend == 1


def test_allocated_compute_enters_c_total_and_unknown_compute_poisons_it() -> None:
    charges = [
        ComputeCharge(request_id="r1", component="embedding", usd=0.0001, seconds=0.2),
        ComputeCharge(request_id="r1", component="judge", usd=0.0002, seconds=0.4),
    ]
    report = build_cost_report([row()], compute=charges)
    assert report.modeled.allocated_compute_known_usd == pytest.approx(0.0003)
    assert report.modeled.c_total_usd == pytest.approx(0.0007 + 0.0003)
    assert report.as_metered.c_total_usd == pytest.approx(0.098 + 0.0003)

    unknown = [*charges, ComputeCharge(request_id="r1", component="nli", usd=None, seconds=None)]
    poisoned = build_cost_report([row()], compute=unknown)
    assert poisoned.modeled.c_total_usd is None
    assert poisoned.modeled.compute_unknown == 1


def test_local_compute_is_reported_separately_from_api_spend() -> None:
    charges = [ComputeCharge(request_id="r1", component="nli", usd=0.001, seconds=2.0)]
    doc = build_cost_report([row()], compute=charges).to_dict()
    assert doc["local_compute"]["seconds_by_component"] == {"nli": 2.0}
    assert doc["local_compute"]["usd_by_component"] == {"nli": 0.001}
    assert "separate from API spend" in doc["local_compute"]["note"]


def test_local_compute_cost_needs_explicit_assumptions() -> None:
    a = LocalComputeAssumptions(
        hardware_cost_usd=1000.0, lifetime_hours=10_000.0, watts=28.0, usd_per_kwh=0.15
    )
    # one hour: 1000/10000 amortization + 0.028 kWh * 0.15
    assert local_compute_cost(3600.0, a) == pytest.approx(0.1 + 0.028 * 0.15)
    with pytest.raises(TypeError):
        LocalComputeAssumptions()  # type: ignore[call-arg]


def test_empty_ledger_reports_no_numbers() -> None:
    report = build_cost_report([])
    assert report.n_attempts == 0
    assert report.as_metered.c_total_usd is None and report.modeled.c_total_usd is None
    assert report.mode is None


# --- per request cost, reduction ----------------------------------------------


def test_per_request_cost_is_none_if_any_attempt_is_unknown() -> None:
    rows = [row(n=1, request_id="a"), row(n=2, request_id="b", cost_usd=None)]
    costs = per_request_costs(rows, "as_metered")
    assert costs["a"] == pytest.approx(0.098)
    assert costs["b"] is None


def _arm(costs: dict[str, float | None], *, model: str = SONNET) -> list[AttemptRecord]:
    return [
        row(n=i, request_id=rid, cost_usd=c, model_id=model)
        for i, (rid, c) in enumerate(costs.items())
    ]


def test_cost_reduction_formula_over_identical_requests() -> None:
    cognyx = _arm({"a": 0.01, "b": 0.02, "c": 0.03})
    baseline = _arm({"a": 0.10, "b": 0.10, "c": 0.10})
    red = cost_reduction(cognyx, baseline, "as_metered", seed=1)
    assert red.n_eligible == 3
    assert red.cognyx_total_usd == pytest.approx(0.06)
    assert red.baseline_total_usd == pytest.approx(0.30)
    assert red.reduction == pytest.approx(1 - 0.06 / 0.30)
    assert red.ci_low is not None and red.ci_high is not None
    assert red.ci_low <= red.reduction <= red.ci_high


def test_missing_counterfactual_is_excluded_and_counted_not_imputed() -> None:
    cognyx = _arm({"a": 0.01, "b": 0.02, "only_cognyx": 0.5})
    baseline = _arm({"a": 0.10, "b": 0.10, "only_baseline": 9.0})
    red = cost_reduction(cognyx, baseline, "as_metered", seed=1)
    assert red.n_eligible == 2
    assert red.n_missing_counterfactual == 2  # one on each side
    assert red.cognyx_total_usd == pytest.approx(0.03)  # the 0.5 outlier is not in it


def test_unknown_cost_request_is_excluded_not_treated_as_zero() -> None:
    cognyx = _arm({"a": 0.01, "b": None})
    baseline = _arm({"a": 0.10, "b": 0.10})
    red = cost_reduction(cognyx, baseline, "as_metered", seed=1)
    assert red.n_eligible == 1
    assert red.n_unknown_cost == 1
    assert red.reduction == pytest.approx(0.9)


def test_failed_request_incurred_cost_still_counts_in_cognyx_total() -> None:
    cognyx = [
        row(n=1, request_id="a", cost_usd=0.02, status="timeout"),
        row(n=2, request_id="b", cost_usd=0.01),
    ]
    baseline = _arm({"a": 0.10, "b": 0.10})
    red = cost_reduction(cognyx, baseline, "as_metered", seed=1)
    assert red.cognyx_total_usd == pytest.approx(0.03)


def test_reduction_is_none_when_nothing_is_comparable() -> None:
    red = cost_reduction(_arm({"a": 0.01}), _arm({"z": 0.1}), "modeled", seed=1)
    assert red.reduction is None and red.n_eligible == 0


def test_reduction_over_modeled_column_uses_modeled_prices() -> None:
    cognyx = _arm({"a": 9.0}, model=HAIKU)  # metered cost deliberately absurd
    baseline = _arm({"a": 9.0}, model=SONNET)
    red = cost_reduction(cognyx, baseline, "modeled", seed=1)
    # haiku 100*0.1/M + 50*0.5/M versus sonnet 100*2/M + 50*10/M
    assert red.reduction == pytest.approx(1 - (100 * 0.1 + 50 * 0.5) / (100 * 2 + 50 * 10))


# --- quality -----------------------------------------------------------------


def test_failed_requests_count_as_quality_failures() -> None:
    cognyx = [
        row(n=1, request_id="a"),
        row(n=2, request_id="b", status="timeout"),  # never served
        row(n=3, request_id="c"),
        row(n=4, request_id="d"),
    ]
    strong = [row(n=i, request_id=r) for i, r in enumerate("abcd", start=10)]
    labels = {"a": 1.0, "c": 1.0, "d": 0.0}
    strong_labels = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}
    q = quality_comparison(cognyx, strong, labels, strong_labels, seed=3)
    assert q.n_paired == 4
    assert q.n_failed_cognyx == 1
    assert q.q_cognyx == pytest.approx(0.5)  # (1 + 0 + 1 + 0) / 4
    assert q.q_strong == pytest.approx(1.0)
    assert q.retention == pytest.approx(0.5)
    assert q.absolute_loss_pp == pytest.approx(50.0)


def test_unlabeled_served_requests_are_excluded_and_counted() -> None:
    cognyx = [row(n=1, request_id="a"), row(n=2, request_id="b")]
    strong = [row(n=3, request_id="a"), row(n=4, request_id="b")]
    q = quality_comparison(cognyx, strong, {"a": 1.0}, {"a": 1.0, "b": 1.0}, seed=1)
    assert q.n_paired == 1
    assert q.n_unlabeled == 1


def test_retention_is_none_for_a_zero_baseline() -> None:
    cognyx = [row(n=1, request_id="a")]
    strong = [row(n=2, request_id="a")]
    q = quality_comparison(cognyx, strong, {"a": 1.0}, {"a": 0.0}, seed=1)
    assert q.retention is None
    assert q.absolute_loss_pp == pytest.approx(-100.0)


def test_quality_with_no_pairs_has_no_numbers() -> None:
    q = quality_comparison([], [], {}, {}, seed=1)
    assert q.n_paired == 0 and q.q_cognyx is None and q.retention is None
