"""Ledger-derived summary and the per-request inspector view (PRD J05). TDD."""

from __future__ import annotations

from typing import Any

import pytest

from app.analytics.reports import DEFAULT_PRICE_TABLE
from app.analytics.summary import inspect_request, summarize_ledger
from app.schemas import AttemptRecord


def row(**kw: Any) -> AttemptRecord:
    base: dict[str, Any] = {
        "attempt_id": f"a{kw.pop('n', 1)}",
        "request_id": "r1",
        "tenant_scope": "t",
        "mode": "replay",
        "role": "strong_direct",
        "model_id": "claude-sonnet-5-5",
        "provider": "replay",
        "input_tokens": 10,
        "output_tokens": 5,
        "harness_overhead_tokens": 0,
        "usage_source": "fixture",
        "price_table_version": DEFAULT_PRICE_TABLE.version,
        "actual_or_estimated": "estimated",
        "cost_usd": None,
        "started": 100.0,
        "finished": 100.5,
        "status": "ok",
    }
    base.update(kw)
    return AttemptRecord(**base)


def test_empty_ledger_has_no_numbers_and_says_so() -> None:
    s = summarize_ledger([], mode=None, now=200.0)
    assert s["sample_count"] == 0 and s["n_requests"] == 0
    assert s["execution_mode"] is None
    assert s["accepted_rate"]["value"] is None  # type: ignore[index]
    assert s["attempt_latency_ms"] == {}
    assert s["quality"]["labeled"] == 0  # type: ignore[index]
    assert s["quality"]["q"] is None  # type: ignore[index]


def test_summary_states_denominators_mode_and_cost_source() -> None:
    rows = [
        row(n=1, request_id="a", role="small_draft", status="ok"),
        row(n=2, request_id="b", role="small_draft", status="rejected"),
        row(n=3, request_id="b", role="strong_escalated", status="ok", started=101, finished=102),
        row(n=4, request_id="c", role="strong_direct"),
    ]
    s = summarize_ledger(rows, mode=None, now=200.0)
    assert s["execution_mode"] == "replay"
    assert s["sample_count"] == 4 and s["n_requests"] == 3
    assert s["usage_sources"] == {"fixture": 4}
    assert s["accepted_rate"]["numerator"] == 1  # type: ignore[index]
    assert s["accepted_rate"]["denominator"] == 2  # requests that had a draft  # type: ignore[index]
    assert s["escalated_rate"]["numerator"] == 1  # type: ignore[index]
    assert s["route_distribution"]["denominator"] == 3  # type: ignore[index]
    assert s["route_distribution"]["counts"] == {  # type: ignore[index]
        "small_accepted": 1,
        "strong_escalated": 1,
        "strong_direct": 1,
    }
    cov = s["cost_coverage"]
    assert cov["as_metered"]["known"] == 0 and cov["as_metered"]["denominator"] == 4  # type: ignore[index]
    assert cov["modeled"]["known"] == 4  # type: ignore[index]


def test_mixed_modes_require_an_explicit_choice() -> None:
    rows = [row(n=1), row(n=2, mode="live", request_id="x")]
    with pytest.raises(ValueError, match="mode"):
        summarize_ledger(rows, mode=None, now=200.0)
    s = summarize_ledger(rows, mode="live", now=200.0)
    assert s["execution_mode"] == "live" and s["sample_count"] == 1
    assert s["modes_present"] == {"replay": 1, "live": 1}


def test_live_latency_is_labeled_harness_dominated() -> None:
    s = summarize_ledger([row(mode="live", usage_source="provider")], mode=None, now=200.0)
    assert any("harness" in n for n in s["notes"])  # type: ignore[union-attr]


def test_window_filters_by_finish_time() -> None:
    rows = [row(n=1, finished=10.0, started=9.0), row(n=2, request_id="r2", finished=190.0)]
    s = summarize_ledger(rows, mode=None, now=200.0, window_s=60.0)
    assert s["sample_count"] == 1
    assert s["time_range"]["window_s"] == 60.0  # type: ignore[index]


def test_failure_reasons_come_from_the_last_attempt_of_unserved_requests() -> None:
    rows = [
        row(n=1, request_id="a", status="timeout"),
        row(n=2, request_id="b", status="error"),
        row(n=3, request_id="c", status="ok"),
    ]
    s = summarize_ledger(rows, mode=None, now=200.0)
    assert s["failures"]["unserved_requests"] == 2  # type: ignore[index]
    assert s["failures"]["by_last_status"] == {"timeout": 1, "error": 1}  # type: ignore[index]


def test_quality_coverage_counts_labeled_and_failed_requests() -> None:
    rows = [
        row(n=1, request_id="a"),
        row(n=2, request_id="b"),
        row(n=3, request_id="c", status="timeout"),
    ]
    s = summarize_ledger(rows, mode=None, now=200.0, quality_labels={"a": 1.0})
    q = s["quality"]
    assert q["labeled"] == 1 and q["failed"] == 1 and q["unlabeled"] == 1
    assert q["denominator"] == 3


def test_inspector_timeline_uses_measured_durations_and_the_mode_watermark() -> None:
    rows = [
        row(n=1, role="small_draft", status="rejected", started=100.0, finished=100.25),
        row(n=2, role="strong_escalated", started=100.3, finished=101.3),
    ]
    view = inspect_request(rows)
    assert view["execution_mode"] == "replay"
    assert view["watermark"] == "REPLAY"
    steps = view["timeline"]
    assert [s["role"] for s in steps] == ["small_draft", "strong_escalated"]  # type: ignore[index]
    assert steps[0]["duration_ms"] == pytest.approx(250.0)  # type: ignore[index]
    assert steps[1]["offset_ms"] == pytest.approx(300.0)  # type: ignore[index]
    assert "end_to_end_ms" in view


def test_inspector_for_no_attempts_is_empty_not_zero() -> None:
    view = inspect_request([])
    assert view["timeline"] == [] and view["end_to_end_ms"] is None
