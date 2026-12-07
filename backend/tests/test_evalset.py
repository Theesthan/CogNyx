"""Integrity of the frozen held-out evaluation set.

Every quality and cost claim rests on this file, so its structure is tested rather
than trusted: four tasks, disjoint groups, no duplicate prompts, and a machine
checkable expected answer for every single item.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

EVALSET = Path(__file__).resolve().parents[2] / "data" / "evalset" / "evalset.jsonl"
TASKS = {"qa", "code", "math", "json"}
PER_TASK = 30


def load_items() -> list[dict[str, object]]:
    if not EVALSET.exists():
        pytest.fail(f"missing eval set at {EVALSET}; run scripts/build_evalset.py")
    with EVALSET.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_shape_and_task_balance() -> None:
    items = load_items()
    counts = Counter(str(i["task"]) for i in items)
    assert set(counts) == TASKS, counts
    for task in TASKS:
        assert counts[task] == PER_TASK, f"{task} has {counts[task]}, expected {PER_TASK}"
    assert len(items) == PER_TASK * len(TASKS)


def test_every_item_is_machine_checkable() -> None:
    from app_eval.checks import CHECKERS

    for item in load_items():
        check = item["check"]
        assert isinstance(check, dict)
        kind = check["kind"]
        assert kind in CHECKERS, f"{item['id']} uses unknown checker {kind!r}"


def test_ids_and_prompts_are_unique() -> None:
    items = load_items()
    ids = [str(i["id"]) for i in items]
    assert len(set(ids)) == len(ids), "duplicate ids"
    prompts = [json.dumps(i["messages"], sort_keys=True) for i in items]
    dupes = [p for p, n in Counter(prompts).items() if n > 1]
    assert not dupes, f"{len(dupes)} duplicated prompts would inflate any cache hit rate"


def test_groups_exist_so_splits_cannot_leak() -> None:
    items = load_items()
    for item in items:
        assert item.get("group"), f"{item['id']} has no group"
    # A group that holds every item of a task gives grouped splitting nothing to do.
    by_task: dict[str, set[str]] = {}
    for item in items:
        by_task.setdefault(str(item["task"]), set()).add(str(item["group"]))
    for task, groups in by_task.items():
        assert len(groups) >= 5, f"{task} has only {len(groups)} groups"


def test_provenance_is_recorded() -> None:
    for item in load_items():
        assert item.get("source"), f"{item['id']} has no source"
        assert item.get("license"), f"{item['id']} has no license"


# --- the checkers themselves -------------------------------------------------


def test_numeric_checker_respects_tolerance() -> None:
    from app_eval.checks import check_numeric

    assert check_numeric("391", {"expected": 391, "tolerance": 0}).score == 1.0
    assert check_numeric("The answer is 391.", {"expected": 391, "tolerance": 0}).score == 1.0
    assert check_numeric("392", {"expected": 391, "tolerance": 0}).score == 0.0
    assert check_numeric("3.14159", {"expected": 3.14, "tolerance": 0.01}).score == 1.0
    # No number at all is a failure, not a pass by absence.
    assert check_numeric("I cannot help with that", {"expected": 391, "tolerance": 0}).score == 0.0


def test_exact_match_normalization_is_documented_and_applied() -> None:
    from app_eval.checks import check_exact_match

    spec = {"expected": "Au", "normalize": ["lower", "strip", "punct"]}
    assert check_exact_match("Au", spec).score == 1.0
    assert check_exact_match("  au. ", spec).score == 1.0
    assert check_exact_match("Ag", spec).score == 0.0
    # A long answer that merely contains the token is not an exact match.
    assert check_exact_match("gold, whose symbol is Au", spec).score == 0.0


def test_json_schema_checker_requires_field_correctness_not_just_valid_json() -> None:
    from app_eval.checks import check_json_schema

    spec = {
        "schema": {
            "type": "object",
            "required": ["name", "age"],
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        },
        "expected_fields": {"name": "Ada", "age": 36},
    }
    assert check_json_schema('{"name": "Ada", "age": 36}', spec).score == 1.0
    # Schema-valid but wrong values must not score as correct.
    assert check_json_schema('{"name": "Bob", "age": 36}', spec).score < 1.0
    # Missing a required field fails the schema.
    assert check_json_schema('{"name": "Ada"}', spec).score == 0.0
    assert check_json_schema("not json at all", spec).score == 0.0
    # A fenced block is a formatting habit, not a wrong answer.
    assert check_json_schema('```json\n{"name": "Ada", "age": 36}\n```', spec).score == 1.0


def test_unit_test_checker_runs_in_an_isolated_subprocess() -> None:
    from app_eval.checks import check_unit_test

    spec = {
        "entry_point": "add",
        "tests": [[[1, 2], 3], [[-1, 1], 0]],
        "timeout_s": 10,
    }
    good = "def add(a, b):\n    return a + b\n"
    assert check_unit_test(good, spec).score == 1.0
    bad = "def add(a, b):\n    return a - b\n"
    assert check_unit_test(bad, spec).score == 0.0
    # Syntactically broken code scores zero and must not raise into the harness.
    assert check_unit_test("def add(a, b)\n  return", spec).score == 0.0


def test_unit_test_checker_survives_hostile_code() -> None:
    from app_eval.checks import check_unit_test

    spec = {"entry_point": "f", "tests": [[[], 1]], "timeout_s": 2}
    # An infinite loop must be killed by the timeout, not hang the evaluation. It hangs on the
    # retry too, so it still scores zero.
    result = check_unit_test("def f():\n    while True:\n        pass\n", spec)
    assert result.score == 0.0
    assert "timeout" in result.detail.lower()


def test_one_sandbox_stall_is_retried_rather_than_scored_as_the_models_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measured 2026-12-07: under CPU load ten correct answers timed out mid-run and then
    passed in 0.1 s each on a re-score. A stall the model did not cause must not score 0."""
    import subprocess

    from app_eval import checks

    calls: list[int] = []

    def stall_once(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(1)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd="python", timeout=kwargs["timeout"])
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="OK\n", stderr="")

    monkeypatch.setattr(checks.subprocess, "run", stall_once)
    spec = {"entry_point": "add", "tests": [[[1, 2], 3]], "timeout_s": 10}
    result = checks.check_unit_test("def add(a, b):\n    return a + b\n", spec)
    assert result.score == 1.0
    assert len(calls) == 2


def test_paired_bootstrap_reports_an_interval() -> None:
    from app_eval.scoring import paired_bootstrap_ci

    a = [1.0] * 40 + [0.0] * 10
    b = [1.0] * 30 + [0.0] * 20
    low, high = paired_bootstrap_ci(a, b, iterations=400, seed=7)
    assert low < high
    # a really is better than b here, so the interval should sit above zero.
    assert low > 0.0


def test_failed_requests_count_as_quality_failures() -> None:
    from app_eval.scoring import aggregate

    report = aggregate(
        [
            {"task": "math", "score": 1.0, "status": "ok"},
            {"task": "math", "score": 0.0, "status": "error"},
            {"task": "qa", "score": 1.0, "status": "ok"},
        ]
    )
    # An error is a zero, never an exclusion that quietly raises the average.
    assert report["micro"] == pytest.approx(2 / 3)
    assert report["n"] == 3
    assert report["failures"] == 1
