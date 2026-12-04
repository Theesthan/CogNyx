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
    structured = [r for r in rows if str(r.get("task")) == "json"]
    spec = canonical_json(dict(declared))
    successful: list[Mapping[str, Any]] = []
    non_compliant: list[str] = []
    for row in structured:
        answer = row.get("answer")
        if str(row.get("status")) != "ok" or not isinstance(answer, str):
            continue
        successful.append(row)
        if validate_output(answer, spec):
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
        "declared_response_format": dict(declared),
        "validator": "app.cache.guard.validate_output (the one the gateway runs)",
        "scope": (
            "Compliance is measured against the constraint the REQUEST declared, which here "
            "is json_object: valid JSON. It is NOT conformance to each item's richer "
            "per-item schema, which the request never sent, so this certifies the weaker of "
            "the two guarantees. Field correctness against the per-item schema is the eval "
            "score, reported separately."
        ),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
