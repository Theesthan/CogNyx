"""G7 evidence: compliance is measured against the constraint the REQUEST declared.

The gateway can only promise what it was asked to enforce. The eval sends
response_format={"type": "json_object"}, so this measures "every served structured response
is valid JSON", not "every response matches the per-item schema". The evidence says so, or
the number would be read as a stronger guarantee than the one that was tested.
"""

from __future__ import annotations

from app_eval.structured import structured_evidence


def row(item_id: str, answer: str | None, status: str = "ok") -> dict[str, object]:
    return {"id": item_id, "task": "json", "answer": answer, "status": status, "score": 1.0}


def test_valid_json_answers_are_compliant_and_the_scope_is_stated() -> None:
    doc = structured_evidence(
        [row("a", '{"x": 1}'), row("b", '{"y": "z"}')], declared={"type": "json_object"}
    )
    assert doc["total"] == 2
    assert doc["successful"] == 2
    assert doc["schema_compliant"] == 2
    assert doc["declared_response_format"] == {"type": "json_object"}
    assert "json_object" in doc["scope"]
    assert doc["mode"] == "live"


def test_an_unparseable_answer_is_not_compliant() -> None:
    doc = structured_evidence(
        [row("a", "Sure! Here is the JSON: {oops")], declared={"type": "json_object"}
    )
    assert doc["total"] == 1 and doc["schema_compliant"] == 0
    assert doc["non_compliant_ids"] == ["a"]


def test_a_failed_request_is_counted_but_is_not_a_successful_response() -> None:
    """A request that never produced a response cannot be schema-compliant OR non-compliant;
    it is a failure, and it still belongs in the denominator."""
    doc = structured_evidence(
        [row("a", '{"x": 1}'), row("b", None, status="error")], declared={"type": "json_object"}
    )
    assert doc["total"] == 2
    assert doc["successful"] == 1
    assert doc["schema_compliant"] == 1
    assert doc["failed"] == 1


def test_non_structured_rows_are_ignored() -> None:
    doc = structured_evidence(
        [row("a", '{"x": 1}'), {"id": "q", "task": "qa", "answer": "Paris", "status": "ok"}],
        declared={"type": "json_object"},
    )
    assert doc["total"] == 1
