"""The adversarial tool-call set: schema-valid answers that can still be wrong.

Why. On the plain tool-call set both arms scored 1.000 and the cascade accepted 40/40 on
STRUCTURAL grounds. That proves the cascade is safe on that workload, but it cannot show
where it would hurt, because nothing ever produced a schema-valid answer with a wrong
value. The hard validators check SHAPE; they cannot check TRUTH. This set is built so the
difference shows up.

Every item is still unambiguous to a careful reader: exactly one answer is defensible. The
difficulty is never ambiguity, because the last set taught that an ambiguous prompt
measures the ambiguity. It comes from one of two sources, declared per item:

- derived: the value is not in the prompt at all and must be computed ("two minutes" -> 120)
- distractor: the value IS in the prompt, but so are other plausible values of the same
  kind, and only one is correct

These tests pin that the set really is adversarial in that sense, rather than merely
feeling harder, and that the ideal answer still passes both the scorer and the response
format the model is given.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.cascade.validators import constraints_from_request, validate
from app.schemas import ChatCompletionRequest
from app_eval.checks import SUPPORTED_SCHEMA_KEYWORDS, run_check
from app_eval.runner import load_evalset

ROOT = Path(__file__).resolve().parents[2]
SET = ROOT / "data" / "evalset" / "toolcalls_adversarial.jsonl"
GENERATOR = ROOT / "scripts" / "build_adversarial_toolcalls.py"


@pytest.fixture(scope="module")
def items() -> list[dict]:
    if not SET.exists():
        subprocess.run([sys.executable, str(GENERATOR)], check=True, cwd=ROOT)
    return load_evalset(SET)


def test_the_set_mirrors_the_plain_one(items: list[dict]) -> None:
    """Same tools and the same shape, so the two runs are comparable."""
    groups = {i["group"] for i in items}
    assert len(items) == 40
    assert len(groups) == 8, sorted(groups)
    assert {i["task"] for i in items} == {"toolcall"}


def test_every_item_declares_how_it_is_adversarial(items: list[dict]) -> None:
    for item in items:
        assert item["adversary"] in {"derived", "distractor"}, item["id"]


def test_a_derived_value_is_not_present_in_the_prompt(items: list[dict]) -> None:
    """If the answer can be copied, the item is not testing derivation."""
    for item in (i for i in items if i["adversary"] == "derived"):
        prompt = item["messages"][-1]["content"]
        for field in item["derived_fields"]:
            value = item["check"]["expected_fields"][field]
            assert str(value) not in prompt, (
                f"{item['id']}: {field}={value} is copyable from {prompt!r}"
            )


def test_a_distractor_item_offers_more_than_one_candidate(items: list[dict]) -> None:
    """A single quoted value is a copy task, not a choice."""
    for item in (i for i in items if i["adversary"] == "distractor"):
        prompt = item["messages"][-1]["content"]
        assert item["distractors"], item["id"]
        for decoy in item["distractors"]:
            assert f'"{decoy}"' in prompt, f"{item['id']}: decoy {decoy!r} missing from the prompt"
        for field in item["derived_fields"]:
            value = item["check"]["expected_fields"][field]
            assert f'"{value}"' in prompt, f"{item['id']}: the answer {value!r} must be present too"


def test_the_ideal_answer_still_passes_the_scorer(items: list[dict]) -> None:
    for item in items:
        ideal = json.dumps(item["check"]["expected_fields"])
        result = run_check(ideal, dict(item["check"]))
        assert result.score == 1.0, f"{item['id']}: {result.detail}"


def test_the_ideal_answer_satisfies_the_declared_response_format(items: list[dict]) -> None:
    for item in items:
        request = ChatCompletionRequest.model_validate(
            {
                "model": "cognyx-auto",
                "messages": item["messages"],
                "response_format": item["response_format"],
            }
        )
        report = validate(
            json.dumps(item["check"]["expected_fields"]), constraints_from_request(request)
        )
        assert report.ok, f"{item['id']}: {[v.code for v in report.violations]}"


def test_a_wrong_value_is_still_schema_valid_and_still_scored_wrong(items: list[dict]) -> None:
    """The whole point. A plausible wrong answer must pass the STRUCTURAL check and fail the
    CORRECTNESS check, or this set cannot separate verification from luck."""
    for item in items:
        wrong = dict(item["check"]["expected_fields"])
        field = item["derived_fields"][0]
        value = wrong[field]
        wrong[field] = value + 1 if isinstance(value, int) and not isinstance(value, bool) else (
            not value if isinstance(value, bool) else f"{value}-wrong"
        )
        request = ChatCompletionRequest.model_validate(
            {
                "model": "cognyx-auto",
                "messages": item["messages"],
                "response_format": item["response_format"],
            }
        )
        report = validate(json.dumps(wrong), constraints_from_request(request))
        assert report.ok, f"{item['id']}: a wrong value must still be SCHEMA VALID"
        assert run_check(json.dumps(wrong), dict(item["check"])).score < 1.0, item["id"]


def test_schemas_use_only_keywords_both_validators_accept(items: list[dict]) -> None:
    for item in items:
        for where in (item["check"]["schema"], item["response_format"]["json_schema"]["schema"]):
            assert not set(where) - SUPPORTED_SCHEMA_KEYWORDS, item["id"]


def test_ids_and_prompts_are_unique(items: list[dict]) -> None:
    assert len({i["id"] for i in items}) == len(items)
    assert len({i["messages"][-1]["content"] for i in items}) == len(items)


def test_the_generator_is_deterministic(items: list[dict]) -> None:
    before = SET.read_bytes()
    subprocess.run([sys.executable, str(GENERATOR)], check=True, cwd=ROOT)
    assert SET.read_bytes() == before


def test_provenance_is_recorded(items: list[dict]) -> None:
    for item in items:
        assert item["source"] == "authored-in-repo"
        assert item["license"].startswith("CC0")
