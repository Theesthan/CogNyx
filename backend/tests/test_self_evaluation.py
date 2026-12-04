"""The evaluation harness (honest-metrics rule). Gate logic is pure and tested here without
running any subprocess or model."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from app.analytics.reports import DEFAULT_PRICE_TABLE
from app.schemas import AttemptRecord

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "self_evaluation.py"


@pytest.fixture(scope="module")
def ev() -> Any:
    spec = importlib.util.spec_from_file_location("self_evaluation", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["self_evaluation"] = mod
    spec.loader.exec_module(mod)
    return mod


def row(
    rid: str,
    cost: float,
    *,
    mode: str = "live",
    model: str = "claude-sonnet-5-5",
    n: int = 0,
    status: str = "ok",
) -> AttemptRecord:
    return AttemptRecord(
        attempt_id=f"{rid}-{model}-{n}",
        request_id=rid,
        tenant_scope="t",
        mode=mode,  # type: ignore[arg-type]
        role="strong_direct",
        model_id=model,
        provider="claude_cli",
        input_tokens=100,
        output_tokens=50,
        harness_overhead_tokens=19_600,
        usage_source="provider" if mode == "live" else "fixture",
        price_table_version=DEFAULT_PRICE_TABLE.version,
        actual_or_estimated="actual",
        cost_usd=cost,
        started=1.0,
        finished=2.0,
        status=status,  # type: ignore[arg-type]
    )


def arm(costs: list[float], **kw: Any) -> list[AttemptRecord]:
    return [row(f"r{i}", c, **kw) for i, c in enumerate(costs)]


def test_with_no_inputs_every_gate_is_no_data_and_none_pass(ev: Any) -> None:
    rows = ev.evaluate_gates(ev.Inputs())
    assert [r.gate for r in rows] == ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9"]
    assert all(r.verdict == "NO DATA" for r in rows)
    assert not any(r.verdict == "PASS" for r in rows)


def test_replay_mode_can_never_satisfy_g4_or_g5(ev: Any) -> None:
    cognyx = arm([0.001] * 5, mode="replay", model="claude-haiku-5-5")
    baseline = arm([1.0] * 5, mode="replay")
    labels = {f"r{i}": 1.0 for i in range(5)}
    rows = {
        r.gate: r
        for r in ev.evaluate_gates(
            ev.Inputs(
                cognyx=cognyx, baseline=baseline, labels_cognyx=labels, labels_baseline=labels
            )
        )
    }
    for g in ("G4", "G5"):
        assert rows[g].verdict == "NO DATA"
        assert rows[g].mode == "replay"
        assert "replay" in rows[g].note


def test_g5_live_miss_is_a_published_fail_with_numbers(ev: Any) -> None:
    # modeled reduction is about 0.5: haiku-priced vs sonnet-priced identical tokens is 0.95,
    # so use the same model on both arms to force a 0% modeled reduction
    cognyx = arm([0.5] * 10, mode="live")
    baseline = arm([1.0] * 10, mode="live")
    g5 = {r.gate: r for r in ev.evaluate_gates(ev.Inputs(cognyx=cognyx, baseline=baseline))}["G5"]
    assert g5.verdict == "FAIL"
    assert g5.n == 10 and g5.denominator == "10 identical requests"
    assert g5.detail["as_metered"]["reduction"] == pytest.approx(0.5)
    assert g5.detail["modeled"]["reduction"] == pytest.approx(0.0)


def test_g5_live_pass_needs_the_modeled_column_to_reach_the_target(ev: Any) -> None:
    cognyx = arm([0.01] * 10, mode="live", model="claude-haiku-5-5")
    baseline = arm([0.10] * 10, mode="live")
    g5 = {r.gate: r for r in ev.evaluate_gates(ev.Inputs(cognyx=cognyx, baseline=baseline))}["G5"]
    assert g5.detail["modeled"]["reduction"] == pytest.approx(0.95)
    assert g5.verdict == "PASS"


def test_g4_fail_when_quality_retention_is_below_target(ev: Any) -> None:
    cognyx = arm([0.01] * 10, mode="live", model="claude-haiku-5-5")
    baseline = arm([0.10] * 10, mode="live")
    base_labels = {f"r{i}": 1.0 for i in range(10)}
    cog_labels = {f"r{i}": (1.0 if i < 9 else 0.0) for i in range(10)}  # 90% of baseline
    g4 = {
        r.gate: r
        for r in ev.evaluate_gates(
            ev.Inputs(
                cognyx=cognyx,
                baseline=baseline,
                labels_cognyx=cog_labels,
                labels_baseline=base_labels,
            )
        )
    }["G4"]
    assert g4.verdict == "FAIL"
    assert g4.detail["retention"] == pytest.approx(0.9)
    assert g4.detail["absolute_loss_pp"] == pytest.approx(10.0)


def test_g4_without_labels_is_no_data_not_pass(ev: Any) -> None:
    cognyx = arm([0.01] * 3, mode="live")
    g4 = {r.gate: r for r in ev.evaluate_gates(ev.Inputs(cognyx=cognyx, baseline=cognyx))}["G4"]
    assert g4.verdict == "NO DATA"


def test_g3_needs_at_least_100_negatives(ev: Any) -> None:
    few = ev.evaluate_gates(
        ev.Inputs(
            cache_eval={
                "false_hits": 0,
                "negatives": 40,
                "paraphrase_hits": 8,
                "paraphrases": 10,
                "mode": "replay",
                "models_present": True,
            }
        )
    )
    assert {r.gate: r for r in few}["G3"].verdict == "NO DATA"
    ok = ev.evaluate_gates(
        ev.Inputs(
            cache_eval={
                "false_hits": 0,
                "negatives": 120,
                "paraphrase_hits": 8,
                "paraphrases": 10,
                "mode": "replay",
                "models_present": True,
            }
        )
    )
    g3 = {r.gate: r for r in ok}["G3"]
    assert g3.verdict == "PASS"
    assert "not proof of zero risk" in g3.note
    assert g3.detail["false_hit_ci"][1] > 0  # a zero count still has an upper bound
    miss = ev.evaluate_gates(
        ev.Inputs(
            cache_eval={
                "false_hits": 2,
                "negatives": 120,
                "paraphrase_hits": 8,
                "paraphrases": 10,
                "mode": "replay",
                "models_present": True,
            }
        )
    )
    assert {r.gate: r for r in miss}["G3"].verdict == "FAIL"


def test_g6_compares_the_measured_p95_to_the_target_without_adjusting_it(ev: Any) -> None:
    rows = ev.evaluate_gates(ev.Inputs(router_latency={"p95_ms": 22.0, "n": 500, "mode": "replay"}))
    g6 = {r.gate: r for r in rows}["G6"]
    assert g6.verdict == "FAIL" and "15" in g6.target
    assert ev.GATE_TARGETS["G6"] == 15.0


def test_g8_needs_every_load_level_and_a_green_fault_suite(ev: Any) -> None:
    levels = {
        str(c): {
            "n": 400,
            "error_rate": 0.0,
            "queue_bounded": True,
            "isolation_leaks": 0,
            "requests_without_ledger_rows": 0,
        }
        for c in (1, 10, 25, 50)
    }
    good = ev.evaluate_gates(
        ev.Inputs(
            load_report={"mode": "replay", "levels": levels},
            fault_suite=ev.SuiteResult("test_faults.py", 28, 0, 28),
        )
    )
    assert {r.gate: r for r in good}["G8"].verdict == "PASS"

    partial = {k: v for k, v in levels.items() if k != "50"}
    missing = ev.evaluate_gates(
        ev.Inputs(
            load_report={"mode": "replay", "levels": partial},
            fault_suite=ev.SuiteResult("test_faults.py", 28, 0, 28),
        )
    )
    assert {r.gate: r for r in missing}["G8"].verdict == "NO DATA"

    bad_levels = {**levels, "25": {**levels["25"], "error_rate": 0.02}}
    failed = ev.evaluate_gates(
        ev.Inputs(
            load_report={"mode": "replay", "levels": bad_levels},
            fault_suite=ev.SuiteResult("test_faults.py", 28, 0, 28),
        )
    )
    assert {r.gate: r for r in failed}["G8"].verdict == "FAIL"


def test_a_failing_suite_is_a_hard_regression_and_a_gate_fail_is_not(ev: Any) -> None:
    broken = [ev.SuiteResult("test_faults.py", 27, 1, 28)]
    assert ev.exit_code(broken, gates=[]) == 1
    clean = [ev.SuiteResult("test_faults.py", 28, 0, 28)]
    fail_gate = ev.GateRow("G5", "0.1", "", 10, "live", ">= 0.60", "FAIL", note="", detail={})
    assert ev.exit_code(clean, gates=[fail_gate]) == 0  # an empirical miss is a result


def test_table_is_printed_with_the_required_columns(ev: Any) -> None:
    text = ev.format_table(ev.evaluate_gates(ev.Inputs()))
    header = text.splitlines()[0]
    for col in ("gate", "measured", "denominator", "n", "mode", "target", "PASS/FAIL"):
        assert col in header
    assert "NO DATA" in text and "PASS" not in text.replace("PASS/FAIL", "")


def test_csv_rows_include_numerator_denominator_and_ci_columns(ev: Any) -> None:
    csv_text = ev.to_csv(ev.evaluate_gates(ev.Inputs()))
    first = csv_text.splitlines()[0]
    for col in ("gate", "measured", "numerator", "denominator", "n", "ci_low", "ci_high", "mode"):
        assert col in first


def test_g3_fails_closed_when_the_semantic_models_were_absent(ev: Any) -> None:
    """An exact-only run cannot establish anything about semantic reuse: its paraphrase
    recall is meaningless and its zero false hits are trivially zero. The evidence says
    which run it was, and the reader must refuse to grade it."""
    exact_only = ev.evaluate_gates(
        ev.Inputs(
            cache_eval={
                "false_hits": 0,
                "negatives": 244,
                "paraphrase_hits": 0,
                "paraphrases": 92,
                "mode": "replay",
                "models_present": False,
            }
        )
    )
    row = {r.gate: r for r in exact_only}["G3"]
    assert row.verdict == "NO DATA", row
    assert "model" in row.measured.lower() or "model" in (row.note or "").lower()


def test_g6_carries_the_synthetic_weights_caveat_into_the_row(ev: Any) -> None:
    """The production-sized router benchmark times a model with SYNTHETIC weights: the
    latency is real, the model was never trained. A row that prints only "p95 124 ms" would
    read as a measurement of the shipped router, which it is not."""
    rows = ev.evaluate_gates(
        ev.Inputs(
            router_latency={
                "p95_ms": 124.4193,
                "n": 2000,
                "mode": "replay",
                "model": "production-sized LightGBM, SYNTHETIC weights (latency only)",
                "weights": "synthetic",
            }
        )
    )
    g6 = {r.gate: r for r in rows}["G6"]
    assert g6.verdict == "FAIL"
    assert "synthetic" in (g6.note or "").lower(), g6.note
