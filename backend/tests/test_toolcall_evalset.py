"""The tool-call eval set: agent turns whose output a validator can actually check.

Why it exists. G5 measured 8.6% on the chat-shaped set, and the reason was structural:
only 10 of 40 items had output any validator could check, so 30 went straight to the strong
model and never drafted. An agent's turns are mostly tool calls, which are schema-
constrained JSON, so the verifiable share should be far higher. This set tests that.

What it is NOT: native `tool_use` blocks. `CompletionResult` is a frozen contract carrying
text, so the adapter raises on a real tool-call turn. These items carry the same thing in
the text channel under a json_schema response format. The MECHANISM under test (a
deterministic validator licenses acceptance, so the small model is attempted and its draft
verified) is identical; the transport is not. Every report says so.

The hardest lesson from the chat set is encoded here: an eval that is wrong about its own
expected answers measures its encoding, not the model. So the fixtures are checked for
self-consistency, not just for shape.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.cascade.validators import constraints_from_request
from app.schemas import ChatCompletionRequest
from app_eval.checks import run_check
from app_eval.runner import load_evalset

ROOT = Path(__file__).resolve().parents[2]
TOOLCALLS = ROOT / "data" / "evalset" / "toolcalls.jsonl"
GENERATOR = ROOT / "scripts" / "build_toolcall_evalset.py"


@pytest.fixture(scope="module")
def items() -> list[dict]:
    if not TOOLCALLS.exists():
        subprocess.run([sys.executable, str(GENERATOR)], check=True, cwd=ROOT)
    return load_evalset(TOOLCALLS)


def test_the_set_is_balanced_across_tools(items: list[dict]) -> None:
    groups: dict[str, int] = {}
    for item in items:
        groups[item["group"]] = groups.get(item["group"], 0) + 1
    assert len(items) == 40
    assert len(groups) == 8, groups
    assert set(groups.values()) == {5}, groups


def test_ids_and_prompts_are_unique(items: list[dict]) -> None:
    assert len({i["id"] for i in items}) == len(items)
    prompts = [i["messages"][-1]["content"] for i in items]
    assert len(set(prompts)) == len(items)


def test_every_item_declares_a_json_schema_the_validators_accept(items: list[dict]) -> None:
    """If the gateway cannot resolve the constraint, nothing licenses acceptance and the
    whole point of the set is lost."""
    for item in items:
        request = ChatCompletionRequest.model_validate(
            {
                "model": "cognyx-auto",
                "messages": item["messages"],
                "response_format": item["response_format"],
            }
        )
        constraints = constraints_from_request(request)
        constraints.assert_supported()
        assert constraints.json_mode == "json_schema", item["id"]
        assert constraints.licenses_acceptance, item["id"]


def test_the_expected_answer_passes_the_items_own_checker(items: list[dict]) -> None:
    """Self-consistency. The chat set shipped three cases whose 'correct' answer scored 0
    because JSON cannot express an int dict key, and one where a correctly accented answer
    failed. Both measured the fixture, not the model."""
    for item in items:
        ideal = json.dumps(item["check"]["expected_fields"])
        result = run_check(ideal, dict(item["check"]))
        assert result.score == 1.0, (
            f"{item['id']}: ideal answer scored {result.score}: {result.detail}"
        )


def test_the_expected_answer_also_satisfies_the_response_format(items: list[dict]) -> None:
    """The schema the MODEL is given and the schema the SCORER uses must agree, or the
    cascade can accept a draft the scorer then marks wrong."""
    from app.cascade.validators import validate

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


def test_a_wrong_tool_choice_is_scored_wrong(items: list[dict]) -> None:
    """The checker must bite: a plausible but incorrect call cannot score full marks."""
    item = items[0]
    wrong = dict(item["check"]["expected_fields"])
    key = next(k for k in wrong if isinstance(wrong[k], str))
    wrong[key] = "definitely-not-the-right-value"
    assert run_check(json.dumps(wrong), dict(item["check"])).score < 1.0


def test_the_generator_is_deterministic(items: list[dict]) -> None:
    before = TOOLCALLS.read_bytes()
    subprocess.run([sys.executable, str(GENERATOR)], check=True, cwd=ROOT)
    assert TOOLCALLS.read_bytes() == before, "a set nobody can reproduce is not evidence"


def test_provenance_is_recorded(items: list[dict]) -> None:
    for item in items:
        assert item["source"] == "authored-in-repo"
        assert item["license"].startswith("CC0")


def test_schemas_use_only_keywords_both_validators_accept(items: list[dict]) -> None:
    """The gateway validates with a real Draft 2020-12 library; the scorer uses a small
    deliberate allowlist. A keyword only one of them knows means the cascade can accept a
    draft the scorer calls invalid, so this set uses the intersection."""
    from app_eval.checks import SUPPORTED_SCHEMA_KEYWORDS

    for item in items:
        for where in (item["check"]["schema"], item["response_format"]["json_schema"]["schema"]):
            unknown = set(where) - SUPPORTED_SCHEMA_KEYWORDS
            assert not unknown, f"{item['id']}: {sorted(unknown)}"


def test_every_literal_argument_is_quoted_in_the_prompt(items: list[dict]) -> None:
    """Measured defect: all three imperfect items across both arms were ambiguity in MY
    prompt, not model error. Both models wrote "Ticket closed." because the prompt ended
    "...channel Ticket closed." and the period is sentence punctuation; haiku titled an
    event "Book Design Review" because the prompt read "Book Design Review at ...".

    So a literal string argument must appear in the prompt inside double quotes: that makes
    its boundaries unambiguous, and an eval that is ambiguous measures the ambiguity.
    """
    for item in items:
        prompt = item["messages"][-1]["content"]
        for field, value in item["check"]["expected_fields"].items():
            if field == "tool" or not isinstance(value, str):
                continue
            assert f'"{value}"' in prompt, (
                f"{item['id']}: {field}={value!r} is not quoted in {prompt!r}"
            )


def test_numeric_arguments_appear_in_the_prompt(items: list[dict]) -> None:
    for item in items:
        prompt = item["messages"][-1]["content"]
        for field, value in item["check"]["expected_fields"].items():
            if isinstance(value, bool) or not isinstance(value, int):
                continue
            assert str(value) in prompt, f"{item['id']}: {field}={value} is not in the prompt"
