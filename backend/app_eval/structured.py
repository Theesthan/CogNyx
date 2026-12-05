"""G7 evidence: were the served structured responses compliant with what was asked for?

Compliance is measured with the SHIPPED validator (`app.cache.guard.validate_output`), the
same one the gateway runs on a final output, so this evidence cannot drift from the
behaviour it is meant to certify.

Scope, which the evidence carries so the number cannot be read as a stronger claim: a
gateway can only enforce the constraint the request declared. The eval declares
`response_format={"type": "json_object"}`, so this measures "every served structured
response is valid JSON". It does NOT measure conformance to each item's richer per-item
schema, which the request never sent. Field-level correctness against that schema is a
separate number and lives in the eval report's scores.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from app.cache.guard import validate_output
from app.cache.keys import canonical_json


def _declared_format(
    row: Mapping[str, Any], fallback: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    """The format this item declared, or the fallback for the chat set's json task, which
    declares none of its own. Anything else is not a structured task."""
    declared = row.get("response_format")
    if isinstance(declared, dict):
        return declared
    return fallback if str(row.get("task")) == "json" else None


def structured_evidence(
    rows: Sequence[Mapping[str, Any]],
    declared: Mapping[str, Any],
    mode: str = "live",
) -> dict[str, Any]:
    """Build reports/structured_eval.json from an eval arm's rows.

    total       every structured item attempted, failures included
    successful  items that produced a response at all
    compliant   successful responses the shipped validator accepts
    """
    # A structured task is one that DECLARED a response format, not one whose task happens
    # to be named "json". Selecting on the name ignored 40 tool-call items that each
    # declared a schema, so G7 reported the chat set's number next to another run's G4/G5.
    structured = [r for r in rows if _declared_format(r, declared) is not None]
    successful: list[Mapping[str, Any]] = []
    non_compliant: list[str] = []
    formats: set[str] = set()
    for row in structured:
        row_format = _declared_format(row, declared)
        assert row_format is not None  # noqa: S101 - guaranteed by the filter above
        formats.add(str(row_format.get("type")))
        answer = row.get("answer")
        if str(row.get("status")) != "ok" or not isinstance(answer, str):
            continue
        successful.append(row)
        # Each item is checked against ITS OWN declared format: validating everything
        # against one blanket format would certify something no request ever asked for.
        if validate_output(answer, canonical_json(dict(row_format))):
            non_compliant.append(str(row["id"]))
    compliant = len(successful) - len(non_compliant)
    return {
        "gate": "G7",
        "mode": mode,
        "execution_mode": mode,
        "total": len(structured),
        "successful": len(successful),
        "failed": len(structured) - len(successful),
        "schema_compliant": compliant,
        "non_compliant_ids": non_compliant,
        "declared_response_formats": sorted(formats),
        "validator": "app.cache.guard.validate_output (the one the gateway runs)",
        "scope": (
            "Compliance is measured per item, against the constraint THAT request declared. "
            "json_object certifies only that the answer is valid JSON; json_schema "
            "certifies conformance to the schema the model was actually given. "
            "declared_response_formats says which were in play. Field correctness is the "
            "eval score, reported separately."
        ),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
