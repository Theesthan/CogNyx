"""Honest labels for the router (PRD J03).

`y = 1` only when the small model's ACTUAL output meets the task rubric AND the strong
model's output, graded independently by the same rubric, also does. Agreement is the rubric's
own equivalence (alias set, numeric tolerance, schema plus field equality): that is the
predefined tolerance, fixed before any output was seen.

The strong model is never assumed correct. When the small model is right but the strong one
is wrong or ungradable, the reference is unreliable, so the label is UNCERTAIN and excluded
from training rather than counted as a positive or a negative. A small model that is
certainly wrong is `y = 0` whatever the strong model did.

Graders are deterministic. They never execute generated code: the `code` task in the pilot is
code COMPREHENSION (predict an output, name a bug) graded by literal match. Grading code
generation needs hidden unit tests in an isolated harness that this repo does not yet have.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from app.cascade.validators import Constraints, validate

TASKS = ("qa", "code", "math", "json")
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


@dataclass(frozen=True)
class Grade:
    correct: bool
    uncertain: bool
    evaluator: str
    note: str


@dataclass(frozen=True)
class Label:
    y: int | None
    uncertain: bool
    reason: str


def _norm(text: str) -> str:
    lowered = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(_ARTICLES.sub(" ", lowered).split())


def _unwrap(text: str) -> str:
    s = " ".join(text.strip().split())
    for wrap in ("`", '"', "'"):
        if len(s) > 1 and s.startswith(wrap) and s.endswith(wrap):
            return s[1:-1].strip()
    return s


def _grade_text(expected: dict[str, Any], text: str) -> Grade:
    literal = expected.get("match") == "literal"
    answers = [str(a) for a in expected["answers"]]
    given = _unwrap(text) if literal else _norm(text)
    targets = answers if literal else [_norm(a) for a in answers]
    name = "literal_match" if literal else "normalized_exact_match"
    if given in targets:
        return Grade(True, False, name, "match")
    haystack = " ".join(text.split()) if literal else given
    contains = any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", haystack) for t in targets if t)
    if contains:
        return Grade(False, True, name, "answer appears inside a longer reply: not gradable")
    return Grade(False, False, name, "no match")


def _grade_math(expected: dict[str, Any], text: str) -> Grade:
    cleaned = _THOUSANDS.sub("", text)
    numbers = _NUMBER.findall(cleaned)
    if not numbers:
        return Grade(False, False, "numeric_tolerance", "no number in the reply")
    target = float(expected["value"])
    tol = float(expected.get("tol", 1e-6))
    value = float(numbers[-1])
    ok = abs(value - target) <= tol * max(1.0, abs(target))
    ambiguous = len(numbers) > 1 and cleaned.strip() != numbers[-1]
    note = "several numbers: the last was graded" if ambiguous else "single number"
    return Grade(ok, ambiguous, "numeric_tolerance", note)


def _same(a: object, b: object) -> bool:
    return type(a) is type(b) and a == b


def _grade_json(expected: dict[str, Any], text: str) -> Grade:
    report = validate(text, Constraints(json_mode="json_schema", json_schema=expected["schema"]))
    if not report.ok:
        codes = ",".join(sorted({v.code for v in report.violations}))
        return Grade(False, False, "schema_and_fields", f"hard validation failed: {codes}")
    doc = json.loads(text)
    wrong = [k for k, v in expected["fields"].items() if not _same(doc.get(k), v)]
    return Grade(
        not wrong,
        False,
        "schema_and_fields",
        "all fields match" if not wrong else f"wrong fields: {','.join(wrong)}",
    )


def grade(task: str, expected: dict[str, Any], text: str) -> Grade:
    if task in ("qa", "code"):
        return _grade_text(expected, text)
    if task == "math":
        return _grade_math(expected, text)
    if task == "json":
        return _grade_json(expected, text)
    msg = f"unknown task {task!r}: refusing to grade it by guesswork"
    raise ValueError(msg)


def make_label(
    small: Grade | None, strong: Grade | None, small_finish: str, strong_finish: str
) -> Label:
    if small is None:
        return Label(None, True, "provider_failure")
    if small_finish != "stop":
        return Label(None, True, "truncated")
    if small.uncertain:
        return Label(None, True, "small_grade_uncertain")
    if not small.correct:
        return Label(0, False, "small_incorrect")
    if strong is None:
        return Label(None, True, "provider_failure")
    if strong_finish != "stop":
        return Label(None, True, "truncated")
    if strong.uncertain:
        return Label(None, True, "strong_grade_uncertain")
    if not strong.correct:
        return Label(None, True, "strong_incorrect_reference_unreliable")
    return Label(1, False, "both_correct")


def _side(call: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "text",
        "finish_reason",
        "input_tokens",
        "output_tokens",
        "harness_overhead_tokens",
        "cost_usd",
        "usage_source",
        "wall_ms",
        "provider_ms",
        "from_cache",
        "error",
    )
    return {k: call.get(k) for k in keys}


def build_pair(
    prompt: dict[str, Any], small: dict[str, Any], strong: dict[str, Any]
) -> dict[str, Any]:
    """One labeled pair row from two independently graded calls. `error` set means the call
    produced no usable output; its text is then not graded."""
    sg = None if small.get("error") else grade(prompt["task"], prompt["expected"], small["text"])
    xg = None if strong.get("error") else grade(prompt["task"], prompt["expected"], strong["text"])
    label = make_label(sg, xg, str(small.get("finish_reason")), str(strong.get("finish_reason")))
    return {
        "prompt_id": prompt["prompt_id"],
        "group": prompt["group"],
        "prompt_sha256": prompt["prompt_sha256"],
        "source": prompt["source"],
        "license": prompt["license"],
        "task": prompt["task"],
        "mode": "live",
        "models": {
            "small": {"id": small["model_id"], "revision": small["model_revision"]},
            "strong": {"id": strong["model_id"], "revision": strong["model_revision"]},
        },
        "small": {**_side(small), "grade": sg.__dict__ if sg else None},
        "strong": {**_side(strong), "grade": xg.__dict__ if xg else None},
        "y": label.y,
        "uncertain": label.uncertain,
        "label_reason": label.reason,
        "evaluator": sg.evaluator if sg else None,
    }
