"""Deterministic hard validators (PRD J04). Pure: no I/O, no model, no network, no execution.

What is checked, exactly:

- JSON: strict parsing (no code fence, no trailing text, no NaN or Infinity, no duplicate keys)
  AND JSON Schema validation (Draft 2020-12). "It parses" is never treated as "it complies".
- Required fields and field types on a top-level object.
- Length, word and line limits, a full-match regular expression, required and forbidden text.
- Python syntax, only when explicitly requested, with `ast.parse`.

AST parsing is syntax evidence and NOT semantic correctness: a draft that parses may still be
wrong, and nothing here runs, imports or evals generated code. Executing benchmark code belongs
in an authorized isolated harness (PRD J04), never on the gateway host.

A constraint this module cannot enforce is REJECTED with `UnsupportedConstraint`; it is never
skipped while the result claims to have validated it. Every report lists `checked`, the checks
that really ran, so a pass can be read as evidence of exactly that and nothing more.
"""

from __future__ import annotations

import ast
import functools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Literal

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError

from app.schemas import ChatCompletionRequest

MAX_VALIDATED_CHARS = 262_144
MAX_SCHEMA_BYTES = 65_536
MAX_VIOLATIONS = 10
# `format` is only an annotation unless enforced, so only formats that are really enforced
# below are accepted. Anything else is unsupported rather than silently ignored.
SUPPORTED_FORMATS = frozenset({"date", "ipv4", "ipv6", "uuid", "regex"})
_FORMAT_CHECKER = FormatChecker(formats=sorted(SUPPORTED_FORMATS))
_UNSUPPORTED_KEYWORDS = frozenset({"$dynamicRef", "$dynamicAnchor", "$vocabulary", "contentSchema"})
_TYPE_CHECKS: dict[str, Any] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


class UnsupportedConstraint(ValueError):  # noqa: N818 - a refusal, named for what it refuses
    """A requested constraint cannot be validated here. Reject the request or route strong
    with an explicit error; never claim the output was validated against it."""


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str  # a path or a count, never a fragment of the draft


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    violations: tuple[Violation, ...]
    checked: tuple[str, ...]


@dataclass(frozen=True)
class Constraints:
    json_mode: Literal["none", "json_object", "json_schema"] = "none"
    json_schema: dict[str, Any] | None = None
    required_fields: tuple[str, ...] = ()
    field_types: dict[str, str] = field(default_factory=dict)
    min_chars: int | None = None
    max_chars: int | None = None
    min_words: int | None = None
    max_words: int | None = None
    max_lines: int | None = None
    exact_lines: int | None = None
    regex_fullmatch: str | None = None
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()
    python_syntax: bool = False

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Any]) -> Constraints:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(spec) - known)
        if unknown:
            msg = f"unsupported constraint(s): {', '.join(unknown)}"
            raise UnsupportedConstraint(msg)
        kwargs: dict[str, Any] = {
            k: tuple(v) if isinstance(v, list) else v for k, v in spec.items()
        }
        return cls(**kwargs)

    @property
    def needs_json(self) -> bool:
        return self.json_mode != "none" or bool(self.required_fields) or bool(self.field_types)

    @property
    def licenses_acceptance(self) -> bool:
        """True when at least one structural check applies. Length and substring limits are
        enforced but are form only: they can reject a draft, never justify accepting one."""
        return (
            self.json_mode != "none"
            or bool(self.required_fields)
            or bool(self.field_types)
            or self.python_syntax
            or self.regex_fullmatch is not None
        )

    def assert_supported(self) -> None:
        if self.json_mode == "json_schema":
            if not isinstance(self.json_schema, dict):
                msg = "json_schema mode requires a schema object"
                raise UnsupportedConstraint(msg)
            _assert_schema_supported(json.dumps(self.json_schema, sort_keys=True))
        bad_types = sorted(set(self.field_types.values()) - set(_TYPE_CHECKS))
        if bad_types:
            msg = f"unsupported field type(s): {', '.join(bad_types)}"
            raise UnsupportedConstraint(msg)
        if self.regex_fullmatch is not None:
            try:
                re.compile(self.regex_fullmatch)
            except re.error as exc:
                msg = f"regex constraint does not compile: {exc}"
                raise UnsupportedConstraint(msg) from exc


@functools.lru_cache(maxsize=128)
def _assert_schema_supported(schema_json: str) -> None:
    if len(schema_json.encode("utf-8")) > MAX_SCHEMA_BYTES:
        msg = "schema is too large to validate safely"
        raise UnsupportedConstraint(msg)
    schema = json.loads(schema_json)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        msg = f"invalid JSON Schema: {exc.message[:120]}"
        raise UnsupportedConstraint(msg) from exc
    _walk_schema(schema)


def _walk_schema(node: object) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _UNSUPPORTED_KEYWORDS:
                msg = f"unsupported schema keyword {key}"
                raise UnsupportedConstraint(msg)
            if key == "$ref" and isinstance(value, str) and not value.startswith("#"):
                msg = "only local $ref values are supported (no remote retrieval)"
                raise UnsupportedConstraint(msg)
            if key == "format" and isinstance(value, str) and value not in SUPPORTED_FORMATS:
                msg = f"unsupported schema format {value!r}: it would not be enforced"
                raise UnsupportedConstraint(msg)
            _walk_schema(value)
    elif isinstance(node, list):
        for item in node:
            _walk_schema(item)


# --- request mapping ---------------------------------------------------------


def constraints_from_request(request: ChatCompletionRequest) -> Constraints:
    """The constraints the frozen request schema can express: the response format only.
    Anything richer (length, python syntax) comes from an explicit resolver the caller
    supplies to the cascade; this build does not guess constraints from prose."""
    fmt = request.response_format
    if fmt is None:
        return Constraints()
    if fmt.type == "json_object":
        return Constraints(json_mode="json_object")
    raw = fmt.json_schema
    if not raw:
        msg = "response_format json_schema without a schema cannot be validated"
        raise UnsupportedConstraint(msg)
    inner = raw.get("schema")
    schema = inner if isinstance(inner, dict) else raw
    return Constraints(json_mode="json_schema", json_schema=dict(schema))


# --- validation --------------------------------------------------------------


class _DuplicateKeyError(ValueError):
    pass


class _NonFiniteError(ValueError):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKeyError(key)
        out[key] = value
    return out


def _no_constants(name: str) -> Any:
    raise _NonFiniteError(name)


def _parse_json(text: str) -> tuple[Any, Violation | None]:
    try:
        return json.loads(
            text, object_pairs_hook=_no_duplicates, parse_constant=_no_constants
        ), None
    except _DuplicateKeyError:
        return None, Violation("json_duplicate_key", "an object repeats a key")
    except _NonFiniteError:
        return None, Violation("json_non_finite", "NaN or Infinity is not valid JSON")
    except (ValueError, RecursionError) as exc:
        return None, Violation("json_invalid", type(exc).__name__)


def _path(error_path: Any) -> str:
    return "$" + "".join(f".{p}" if isinstance(p, str) else f"[{p}]" for p in error_path)


def _check_json(text: str, c: Constraints, checked: list[str]) -> list[Violation]:
    value, failure = _parse_json(text)
    checked.append("json_parse")
    if failure is not None:
        return [failure]
    out: list[Violation] = []
    needs_object = c.json_mode == "json_object" or c.required_fields or c.field_types
    if needs_object and not isinstance(value, dict):
        return [Violation("json_not_object", "the top-level value is not an object")]
    if c.json_mode == "json_schema" and c.json_schema is not None:
        checked.append("json_schema")
        validator = Draft202012Validator(c.json_schema, format_checker=_FORMAT_CHECKER)
        errors = sorted(validator.iter_errors(value), key=lambda e: _path(e.absolute_path))
        out += [
            Violation("schema_violation", f"{_path(e.absolute_path)}: {e.validator}")
            for e in errors[:MAX_VIOLATIONS]
        ]
    if c.required_fields and isinstance(value, dict):
        checked.append("required_fields")
        out += [
            Violation("missing_required_field", name)
            for name in c.required_fields
            if name not in value
        ]
    if c.field_types and isinstance(value, dict):
        checked.append("field_types")
        out += [
            Violation("wrong_field_type", name)
            for name, kind in c.field_types.items()
            if name in value and not _TYPE_CHECKS[kind](value[name])
        ]
    return out


def _check_form(text: str, c: Constraints, checked: list[str]) -> list[Violation]:
    out: list[Violation] = []
    length_rules = (c.min_chars, c.max_chars, c.min_words, c.max_words)
    if any(r is not None for r in length_rules):
        checked.append("length")
        words = len(text.split())
        if c.min_chars is not None and len(text) < c.min_chars:
            out.append(Violation("too_short", f"{len(text)} < {c.min_chars}"))
        if c.max_chars is not None and len(text) > c.max_chars:
            out.append(Violation("too_long", f"{len(text)} > {c.max_chars}"))
        if c.min_words is not None and words < c.min_words:
            out.append(Violation("too_few_words", f"{words} < {c.min_words}"))
        if c.max_words is not None and words > c.max_words:
            out.append(Violation("too_many_words", f"{words} > {c.max_words}"))
    if c.max_lines is not None or c.exact_lines is not None:
        checked.append("lines")
        lines = len(text.rstrip("\n").split("\n")) if text else 0
        if c.max_lines is not None and lines > c.max_lines:
            out.append(Violation("too_many_lines", f"{lines} > {c.max_lines}"))
        if c.exact_lines is not None and lines != c.exact_lines:
            out.append(Violation("wrong_line_count", f"{lines} != {c.exact_lines}"))
    if c.must_contain or c.must_not_contain:
        checked.append("substrings")
        out += [
            Violation("missing_substring", f"#{i}")
            for i, s in enumerate(c.must_contain)
            if s not in text
        ]
        out += [
            Violation("forbidden_substring", f"#{i}")
            for i, s in enumerate(c.must_not_contain)
            if s in text
        ]
    return out


def validate(text: str, constraints: Constraints) -> ValidationReport:
    """Run every requested hard check. Raises UnsupportedConstraint rather than skip one."""
    constraints.assert_supported()
    checked = ["non_empty"]
    if len(text) > MAX_VALIDATED_CHARS:
        return ValidationReport(
            False, (Violation("output_too_large", str(len(text))),), tuple(checked)
        )
    if not text.strip():
        return ValidationReport(False, (Violation("empty_output", "no content"),), tuple(checked))
    violations: list[Violation] = []
    if constraints.needs_json:
        violations += _check_json(text, constraints, checked)
    violations += _check_form(text, constraints, checked)
    if constraints.regex_fullmatch is not None:
        checked.append("regex_fullmatch")
        if re.fullmatch(constraints.regex_fullmatch, text) is None:
            violations.append(Violation("regex_mismatch", "no full match"))
    if constraints.python_syntax:
        checked.append("python_syntax")
        try:
            ast.parse(text, filename="<draft>", mode="exec")
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            line = getattr(exc, "lineno", None)
            violations.append(Violation("syntax_error", f"line {line}" if line else "unparseable"))
    return ValidationReport(not violations, tuple(violations), tuple(checked))
