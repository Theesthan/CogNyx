"""Exporting an eval arm into a real ledger, so the gates grade the same rows production would.

G4 and G5 read AttemptRecords, not eval reports. Writing the eval through the real Ledger
means the modeled cost column is computed by the same code the gateway uses, and a rejected
draft is a row of its own rather than a footnote.
"""

from __future__ import annotations

from pathlib import Path

from app.analytics.ledger import Ledger
from app_eval.ledger_export import export_arm


def row(item_id: str, model: str, score: float, status: str = "ok") -> dict[str, object]:
    return {
        "id": item_id,
        "task": "json",
        "group": "json/a",
        "model_id": model,
        "score": score,
        "status": status,
        "input_tokens": 10,
        "output_tokens": 20,
        "harness_overhead_tokens": 19_000,
        "cost_usd": 0.5,
        "usage_source": "provider",
        "execution_mode": "live",
        "latency_ms": 12.0,
    }


def test_a_single_model_arm_writes_one_row_per_item(tmp_path: Path) -> None:
    path = tmp_path / "arm.sqlite"
    labels = export_arm(
        str(path), [row("a1", "claude-sonnet-5-5", 1.0), row("a2", "claude-sonnet-5-5", 0.0)]
    )
    rows = Ledger(str(path)).all_attempts()
    assert [r.request_id for r in rows] == ["a1", "a2"]
    assert {r.role for r in rows} == {"strong_direct"}
    assert labels == {"a1": 1.0, "a2": 0.0}
    assert rows[0].input_tokens == 10 and rows[0].harness_overhead_tokens == 19_000


def test_a_failed_item_is_still_a_row_and_still_a_label(tmp_path: Path) -> None:
    """A failure is a quality failure, not a missing sample, and its attempt still happened."""
    path = tmp_path / "arm.sqlite"
    labels = export_arm(str(path), [row("a1", "claude-sonnet-5-5", 0.0, status="error")])
    rows = Ledger(str(path)).all_attempts()
    assert rows[0].status == "error"
    assert labels == {"a1": 0.0}


def test_a_cascade_item_writes_every_attempt_under_one_request_id(tmp_path: Path) -> None:
    path = tmp_path / "cascade.sqlite"
    item = row("a1", "cascade[small->strong]", 1.0)
    attempts = [
        {
            "request_key": "k1",
            "role": "small_draft",
            "model_id": "claude-haiku-5-5",
            "input_tokens": 10,
            "output_tokens": 5,
            "harness_overhead_tokens": 19_000,
            "cost_usd_as_metered": None,
            "usage_source": "fixture",
        },
        {
            "request_key": "k1",
            "role": "strong_escalated",
            "model_id": "claude-sonnet-5-5",
            "input_tokens": 10,
            "output_tokens": 20,
            "harness_overhead_tokens": 19_500,
            "cost_usd_as_metered": 0.5,
            "usage_source": "provider",
        },
    ]
    labels = export_arm(str(path), [item], attempts=attempts, keys={"a1": "k1"})
    rows = Ledger(str(path)).all_attempts()
    assert len(rows) == 2, "the rejected draft is a row of its own; it was paid for"
    assert {r.request_id for r in rows} == {"a1"}
    assert [r.role for r in rows] == ["small_draft", "strong_escalated"]
    assert [r.model_id for r in rows] == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert labels == {"a1": 1.0}, "the label is the served answer's score, once per request"


def test_exporting_twice_to_one_path_cannot_silently_double_the_rows(tmp_path: Path) -> None:
    """The ledger is append-only by design, so a second export into the same file doubled
    every arm's cost and quietly inverted the G5 comparison. An evidence export is a
    per-run artifact: it replaces, and it never appends to what a previous run wrote."""
    path = tmp_path / "arm.sqlite"
    export_arm(str(path), [row("a1", "claude-sonnet-5-5", 1.0)])
    export_arm(str(path), [row("a1", "claude-sonnet-5-5", 1.0)])
    rows = Ledger(str(path)).all_attempts()
    assert len(rows) == 1, f"expected one row per item, got {len(rows)}"


def test_appending_is_still_possible_when_it_is_asked_for(tmp_path: Path) -> None:
    path = tmp_path / "arm.sqlite"
    export_arm(str(path), [row("a1", "claude-sonnet-5-5", 1.0)])
    export_arm(str(path), [row("a2", "claude-sonnet-5-5", 1.0)], fresh=False)
    assert {r.request_id for r in Ledger(str(path)).all_attempts()} == {"a1", "a2"}


def test_a_ledger_releases_its_file_when_closed(tmp_path: Path) -> None:
    """Windows keeps a sqlite file locked while a connection is open, so a per-run evidence
    export could not replace the file a previous export left behind."""
    path = tmp_path / "closeme.sqlite"
    ledger = Ledger(str(path))
    ledger.close()
    path.unlink()  # raises PermissionError on Windows if the connection is still open
    assert not path.exists()


def test_a_fresh_export_refuses_to_delete_a_ledger_it_did_not_write(tmp_path: Path) -> None:
    """`--ledger` names a path this export REPLACES. Pointed at a real ledger it would
    silently destroy an audit trail, so it refuses anything whose rows are not its own."""
    import pytest as _pytest

    path = tmp_path / "production.sqlite"
    production = Ledger(str(path))
    record = _production_row()
    production.write_attempt(record)
    production.close()

    with _pytest.raises(ValueError, match="not an evaluation ledger"):
        export_arm(str(path), [row("a1", "claude-sonnet-5-5", 1.0)])
    assert len(Ledger(str(path)).all_attempts()) == 1, "the existing ledger is untouched"


def _production_row():  # type: ignore[no-untyped-def]
    from app.schemas import AttemptRecord

    return AttemptRecord(
        attempt_id="att_real",
        request_id="req_real",
        tenant_scope="tenant:kabc123",
        mode="live",
        role="strong_direct",
        model_id="claude-sonnet-5-5",
        provider="claude_cli",
        input_tokens=1,
        output_tokens=1,
        harness_overhead_tokens=0,
        usage_source="provider",
        price_table_version="2026-12-04",
        actual_or_estimated="actual",
        cost_usd=0.1,
        started=1.0,
        finished=2.0,
        status="ok",
    )
