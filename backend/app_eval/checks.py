"""Deterministic checkers for the held-out evaluation set.

One rule governs this file: a checker returns a score, never an excuse. An answer
that is absent, unparseable, hostile or timed out scores 0.0, because PRD section 6
counts a failed request as a quality failure rather than excluding it.
"""

from __future__ import annotations

import json
import re
import subprocess  # noqa: S404
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from typing import Any

_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_FENCE = re.compile(r"```(?:json|python)?\s*(.*?)```", flags=re.DOTALL)


@dataclass(frozen=True)
class CheckResult:
    score: float
    detail: str


def _strip_fence(text: str) -> str:
    """Models fence their output. A fence is a formatting habit, not a wrong answer."""
    match = _FENCE.search(text)
    return match.group(1).strip() if match else text.strip()


def normalize(text: str, steps: list[str]) -> str:
    out = unicodedata.normalize("NFKC", text)
    for step in steps:
        if step == "lower":
            out = out.lower()
        elif step == "strip":
            out = out.strip()
        elif step == "punct":
            out = _PUNCT.sub("", out)
        elif step == "collapse_ws":
            out = " ".join(out.split())
        elif step == "fold_accents":
            # "Brasilia" written correctly carries an accent; an unaccented fixture would
            # otherwise score a right answer 0 and measure the fixture's typography.
            out = "".join(
                c for c in unicodedata.normalize("NFD", out) if not unicodedata.combining(c)
            )
        else:
            msg = f"unknown normalization step {step!r}"
            raise ValueError(msg)
    return out.strip()


def check_numeric(answer: str, spec: dict[str, Any]) -> CheckResult:
    """The last number in the answer, within tolerance.

    The last one rather than the first: a model that shows its working ends on its
    conclusion. If there is no number, that is a failure.
    """
    matches = _NUMBER.findall(answer.replace(",", ""))
    if not matches:
        return CheckResult(0.0, "no number in the answer")
    try:
        got = float(matches[-1])
    except ValueError:
        return CheckResult(0.0, f"unparseable number {matches[-1]!r}")
    expected = float(spec["expected"])
    tolerance = float(spec.get("tolerance", 0.0))
    if abs(got - expected) <= tolerance:
        return CheckResult(1.0, f"{got} within {tolerance} of {expected}")
    return CheckResult(0.0, f"{got} != {expected} (tolerance {tolerance})")


def check_exact_match(answer: str, spec: dict[str, Any]) -> CheckResult:
    steps = list(spec.get("normalize", ["lower", "strip", "punct"]))
    got = normalize(_strip_fence(answer), steps)
    expected = normalize(str(spec["expected"]), steps)
    accepted = {expected} | {normalize(str(a), steps) for a in spec.get("also_accept", [])}
    if got in accepted:
        return CheckResult(1.0, "exact match after documented normalization")
    return CheckResult(0.0, f"{got!r} not in {sorted(accepted)!r}")


# Deliberately small: this checker scores FIELD CORRECTNESS, not full JSON Schema validity.
# Named so an eval set can assert it uses only keywords the gateway's validator also knows.
SUPPORTED_SCHEMA_KEYWORDS = frozenset({"type", "required", "properties", "items", "enum"})


def _validate_schema(instance: object, schema: dict[str, Any]) -> str | None:
    """A deliberately small JSON Schema subset: object, required, property types.

    Enough for the structured tasks in the eval set, and small enough to read. It
    rejects what it cannot check rather than passing it (the fail-closed rule).
    """
    unknown = set(schema) - SUPPORTED_SCHEMA_KEYWORDS
    if unknown:
        return f"schema uses unsupported keywords {sorted(unknown)}"
    expected_type = schema.get("type")
    checks: dict[str, type | tuple[type, ...]] = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
    }
    if expected_type is not None:
        python_type = checks.get(str(expected_type))
        if python_type is None:
            return f"schema uses unsupported type {expected_type!r}"
        if expected_type == "integer" and isinstance(instance, bool):
            return "expected integer, got boolean"
        if not isinstance(instance, python_type):
            return f"expected {expected_type}, got {type(instance).__name__}"
    if "enum" in schema and instance not in schema["enum"]:
        return f"{instance!r} not in enum"
    if isinstance(instance, dict):
        for field in schema.get("required", []):
            if field not in instance:
                return f"missing required field {field!r}"
        for field, subschema in schema.get("properties", {}).items():
            if field in instance:
                error = _validate_schema(instance[field], subschema)
                if error:
                    return f"{field}: {error}"
    if isinstance(instance, list) and "items" in schema:
        for index, element in enumerate(instance):
            error = _validate_schema(element, schema["items"])
            if error:
                return f"[{index}]: {error}"
    return None


def check_json_schema(answer: str, spec: dict[str, Any]) -> CheckResult:
    """Schema compliance is necessary, field correctness is the score.

    Valid JSON with the wrong values is a wrong answer, so schema validity alone
    cannot reach 1.0 (PRD section 6, gate G7).
    """
    try:
        parsed = json.loads(_strip_fence(answer))
    except ValueError as exc:
        return CheckResult(0.0, f"not valid JSON: {exc}")
    error = _validate_schema(parsed, dict(spec["schema"]))
    if error:
        return CheckResult(0.0, f"schema violation: {error}")
    expected_fields = dict(spec.get("expected_fields", {}))
    if not expected_fields:
        return CheckResult(1.0, "schema compliant, no field expectations declared")
    if not isinstance(parsed, dict):
        return CheckResult(0.0, "field expectations require a JSON object")
    correct = sum(1 for key, value in expected_fields.items() if parsed.get(key) == value)
    score = correct / len(expected_fields)
    return CheckResult(score, f"{correct}/{len(expected_fields)} fields correct")


_RUNNER = '''
import json, sys
_CASES = json.loads({cases!r})
def _norm(v):
    # The expected values are loaded from JSON, where OBJECT KEYS ARE ALWAYS STRINGS and
    # there is no tuple. A correct Python answer may return {{1: "a"}} or (1, 2), which the
    # fixture cannot spell, so both sides are projected the same way before comparing.
    # Stated limitation: this eval therefore cannot tell {{1: x}} from {{"1": x}}, nor a
    # tuple from a list. Values are untouched, so a wrong ANSWER is still wrong.
    if isinstance(v, dict):
        return {{str(k): _norm(x) for k, x in v.items()}}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    return v
{candidate}
_entry = {entry!r}
_fn = globals().get(_entry)
if not callable(_fn):
    print("MISSING_ENTRY")
    sys.exit(3)
for _args, _want in _CASES:
    try:
        _got = _fn(*_args)
    except Exception as exc:
        print("RAISED:" + type(exc).__name__)
        sys.exit(2)
    if _norm(_got) != _norm(_want):
        print("WRONG:" + repr(_got) + "!=" + repr(_want))
        sys.exit(1)
print("OK")
'''


def _run_sandboxed(program: str, timeout: float) -> subprocess.CompletedProcess[str] | None:
    """One confined run; None when it outlived the timeout."""
    with tempfile.TemporaryDirectory(prefix="cognyx-eval-") as cwd:
        try:
            return subprocess.run(  # noqa: S603
                [sys.executable, "-I", "-c", program],
                cwd=cwd,
                env={"PATH": ""},
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None


def check_unit_test(answer: str, spec: dict[str, Any]) -> CheckResult:
    """Run the candidate against hidden tests in the authorized benchmark harness.

    Comparison convention: the expected values come from JSON, so dict keys are compared as
    strings and tuples as lists on BOTH sides (see `_norm` in the runner). Without it a
    correct `invert_dict({"a": 1}) -> {1: "a"}` scored 0 and the eval was measuring its own
    encoding rather than the model.

    This executes model-generated code, so it is confined: an isolated interpreter
    (`-I`, which also drops the working directory from sys.path), an empty working
    directory, no inherited environment, and a hard timeout. It exists only for
    benchmark scoring and must never be pointed at live user traffic (PRD J04).
    """
    candidate = _strip_fence(answer)
    if not candidate.strip():
        return CheckResult(0.0, "empty answer")
    program = _RUNNER.format(
        cases=json.dumps(spec["tests"]),
        candidate=candidate,
        entry=str(spec["entry_point"]),
    )
    timeout = float(spec.get("timeout_s", 10))
    # ponytail: one retry. Under CPU load ten correct answers stalled past the timeout and
    # then passed in 0.1 s each (measured 2026-12-07); code that really hangs hangs twice.
    proc = _run_sandboxed(program, timeout) or _run_sandboxed(program, timeout)
    if proc is None:
        return CheckResult(0.0, f"timeout after {timeout}s, twice")
    out = (proc.stdout or "").strip().splitlines()
    tail = out[-1] if out else ""
    if proc.returncode == 0 and tail == "OK":
        return CheckResult(1.0, "all hidden tests passed")
    if tail:
        return CheckResult(0.0, tail[:200])
    return CheckResult(0.0, f"exit {proc.returncode}: {(proc.stderr or '').strip()[:200]}")


CHECKERS = {
    "numeric": check_numeric,
    "exact_match": check_exact_match,
    "json_schema": check_json_schema,
    "unit_test": check_unit_test,
}


def run_check(answer: str, check: dict[str, Any]) -> CheckResult:
    checker = CHECKERS.get(str(check["kind"]))
    if checker is None:
        return CheckResult(0.0, f"unknown checker {check['kind']!r}")
    return checker(answer, check)
