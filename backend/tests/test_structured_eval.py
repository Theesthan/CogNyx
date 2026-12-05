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
    assert doc["declared_response_formats"] == ["json_object"]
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


def test_a_structured_task_is_one_that_declared_a_format_not_one_named_json() -> None:
    """Selecting on task=="json" silently ignored 40 tool-call items that each declared a
    json_schema, so G7 reported 10/10 from the CHAT set while G4 and G5 came from the
    tool-call run: two workloads in one table, which is exactly what must not happen."""
    rows = [
        {"id": "a", "task": "toolcall", "answer": '{"tool":"read_file","path":"x"}', "status": "ok",
         "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}},
        {"id": "b", "task": "qa", "answer": "Paris", "status": "ok"},
    ]
    doc = structured_evidence(rows, declared={"type": "json_object"})
    assert doc["total"] == 1, "the tool-call item is structured; the qa item is not"
    assert doc["schema_compliant"] == 1


def test_an_item_is_checked_against_its_own_declared_format() -> None:
    """Each item carries its own schema. Validating all of them against one blanket format
    would certify something no request ever asked for."""
    strict = {"type": "object", "properties": {"tool": {"type": "string"}}, "required": ["tool"]}
    rows = [
        {"id": "good", "task": "toolcall", "answer": '{"tool":"read_file"}', "status": "ok",
         "response_format": {"type": "json_schema", "json_schema": {"schema": strict}}},
        {"id": "bad", "task": "toolcall", "answer": '{"nope":1}', "status": "ok",
         "response_format": {"type": "json_schema", "json_schema": {"schema": strict}}},
    ]
    doc = structured_evidence(rows, declared={"type": "json_object"})
    assert doc["total"] == 2
    assert doc["schema_compliant"] == 1
    assert doc["non_compliant_ids"] == ["bad"]
