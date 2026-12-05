"""The arithmetic tool-call set: a plausible wrong answer is one slip away.

Why. The adversarial set moved both models off 1.000, but across 80 tool-call items haiku
produced ZERO schema-valid-but-wrong outputs; its one failure was malformed JSON, which the
validators caught. So the failure that defeats structural verification was unmeasured, not
disproven. Multi-step arithmetic is where a well-formed wrong value is cheapest to produce:
an integer that is off by one carry is exactly as schema-valid as the right one.

Every answer is computed by code from the same numbers the prompt is rendered from, so the
key cannot drift from the prose. The pinned values below were derived BY HAND from the
prose, independently of that code, one per template plus the two edge cases a template can
get wrong (a leap day, and a division that comes out exact).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from app.cascade.validators import constraints_from_request, validate
from app.schemas import ChatCompletionRequest
from app_eval.checks import SUPPORTED_SCHEMA_KEYWORDS, run_check
from app_eval.runner import load_evalset

ROOT = Path(__file__).resolve().parents[2]
SET = ROOT / "data" / "evalset" / "toolcalls_arithmetic.jsonl"
Item = dict[str, Any]
GENERATOR = ROOT / "scripts" / "build_arithmetic_toolcalls.py"

HAND_DERIVED = {
    "arith-create-invoice-01": ("total_cents", 17315),
    "arith-set-stock-01": ("quantity", 338),
    "arith-run-command-01": ("timeout_s", 4785),
    "arith-db-query-01": ("limit", 6537),
    "arith-schedule-event-01": ("date", "2027-01-05"),
    "arith-schedule-event-03": ("date", "2028-03-01"),  # crosses 29 February 2028
    "arith-set-limit-01": ("bytes", 3757891584),
    "arith-transfer-budget-01": ("amount", 33784),
    "arith-scale-service-01": ("replicas", 26),
    "arith-scale-service-02": ("replicas", 43),  # 5000 / 125 is exact: no rounding up
}


@pytest.fixture(scope="module")
def items() -> list[Item]:
    if not SET.exists():
        subprocess.run([sys.executable, str(GENERATOR)], check=True, cwd=ROOT)
    return load_evalset(SET)


def _request(item: Item) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": "cognyx-auto",
            "messages": item["messages"],
            "response_format": item["response_format"],
        }
    )


def _computed(item: Item) -> tuple[str, Any]:
    (field,) = item["derived_fields"]
    return field, item["check"]["expected_fields"][field]


def _plausibly_wrong(value: Any) -> Any:
    """The slip the set exists to catch: one off, or the next day."""
    if isinstance(value, int):
        return value + 1
    return (date.fromisoformat(value) + timedelta(days=1)).isoformat()


def test_the_set_has_the_shape_of_the_other_tool_call_sets(items: list[Item]) -> None:
    assert len(items) == 40
    assert len({i["group"] for i in items}) == 8
    assert {i["task"] for i in items} == {"toolcall"}
    assert {i["adversary"] for i in items} == {"derived"}


def test_every_item_has_exactly_one_computed_field(items: list[Item]) -> None:
    for item in items:
        assert len(item["derived_fields"]) == 1, item["id"]


def test_hand_derived_answers_match_the_generated_key(items: list[Item]) -> None:
    by_id = {i["id"]: i for i in items}
    for item_id, (field, value) in HAND_DERIVED.items():
        assert _computed(by_id[item_id]) == (field, value), item_id


def test_the_answer_cannot_be_copied_from_the_prompt(items: list[Item]) -> None:
    """Digit boundaries, so 26 is not "found" inside 26449, and both 33784 and 33,784."""
    for item in items:
        prompt = item["messages"][-1]["content"]
        _, value = _computed(item)
        forms = {str(value)} | ({f"{value:,}"} if isinstance(value, int) else set())
        for form in forms:
            pattern = rf"(?<!\d){re.escape(form)}(?!\d)"
            assert not re.search(pattern, prompt), f"{item['id']}: {form} is in {prompt!r}"


def test_the_ideal_answer_passes_the_scorer_and_the_declared_format(items: list[Item]) -> None:
    for item in items:
        ideal = json.dumps(item["check"]["expected_fields"])
        assert run_check(ideal, dict(item["check"])).score == 1.0, item["id"]
        report = validate(ideal, constraints_from_request(_request(item)))
        assert report.ok, f"{item['id']}: {[v.code for v in report.violations]}"


def test_a_slip_is_schema_valid_and_scored_wrong(items: list[Item]) -> None:
    """The property the set depends on: the validators pass it, the scorer does not."""
    for item in items:
        field, value = _computed(item)
        wrong = {**item["check"]["expected_fields"], field: _plausibly_wrong(value)}
        answer = json.dumps(wrong)
        assert validate(answer, constraints_from_request(_request(item))).ok, item["id"]
        assert run_check(answer, dict(item["check"])).score < 1.0, item["id"]


def test_schemas_use_only_keywords_both_validators_accept(items: list[Item]) -> None:
    for item in items:
        for where in (item["check"]["schema"], item["response_format"]["json_schema"]["schema"]):
            assert not set(where) - SUPPORTED_SCHEMA_KEYWORDS, item["id"]


def test_ids_and_prompts_are_unique(items: list[Item]) -> None:
    assert len({i["id"] for i in items}) == len(items)
    assert len({i["messages"][-1]["content"] for i in items}) == len(items)


def test_the_generator_is_deterministic(items: list[Item]) -> None:
    before = SET.read_bytes()
    subprocess.run([sys.executable, str(GENERATOR)], check=True, cwd=ROOT)
    assert SET.read_bytes() == before


def test_provenance_is_recorded(items: list[Item]) -> None:
    for item in items:
        assert item["source"] == "authored-in-repo"
        assert item["license"].startswith("CC0")
