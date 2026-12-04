"""Cache eligibility (J02). Deterministic, English-only, and conservative on purpose.

The guard is consulted three times for every cached answer: before lookup, before write and
before serve. Any request it cannot positively classify as safe is bypassed, and the reason
is a stable code so the bypass histogram is measurable.

Honest limits, stated here so no one has to guess: these are regular expressions, not a
classifier. They will miss paraphrased PII, names, addresses and anything non-English, which
is why the non-Latin and obfuscated-Unicode cases bypass instead of being scanned, and why
semantic reuse additionally requires tenant opt-in and a strict task allowlist (tenancy rule).
Sensitive-data detection is never the only protection.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

from app.cache.keys import CacheInput, all_text, system_text, text_digest, user_text

MAX_REQUEST_CHARS = 20_000
MAX_RESPONSE_CHARS = 64_000
MAX_SEMANTIC_QUERY_CHARS = 400


@dataclass(frozen=True)
class GuardDecision:
    eligible: bool
    reason: str


_OK = GuardDecision(True, "eligible")


def _no(reason: str) -> GuardDecision:
    return GuardDecision(False, reason)


# --- text hygiene ------------------------------------------------------------


def _unicode_problem(text: str) -> str | None:
    """Invisible and bidi characters can hide a time word or a secret from a regex, and a
    non-Latin script cannot be classified by English patterns. Both are 'uncertain'."""
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in {"Cf", "Co", "Cn", "Cs"} or (cat == "Cc" and ch not in "\n\r\t"):
            return "obfuscated_unicode"
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] == "L" and not unicodedata.name(ch, "").startswith("LATIN"):
            return "unsupported_language"
        if cat == "Nd" and ord(ch) > 127:
            return "unsupported_language"
    return None


# --- detectors ---------------------------------------------------------------

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_CARD_RUN = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PHONE_RUN = re.compile(r"(?<![\w.])\+?\(?\d[\d\s().-]{6,}\d(?!\w)")
_SECRET = re.compile(
    r"\bsk-[A-Za-z0-9_-]{16,}|\bAKIA[0-9A-Z]{16}\b|\bghp_[A-Za-z0-9]{20,}"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\."
    r"|-----BEGIN [A-Z ]*PRIVATE KEY"
    r"|\b(?:password|passwd|pwd|passcode|secret|api[ _-]?key|token|bearer)\b\s*(?:is|=|:)\s*\S{4,}"
    r"|\b(?=[A-Za-z0-9_+/-]*\d)(?=[A-Za-z0-9_+/-]*[A-Za-z])[A-Za-z0-9_+/-]{32,}\b",
    re.IGNORECASE,
)
_USER_DECL = re.compile(
    r"\b(?:my|our)\s+(?:(?:full|first|last|home|work|mobile|cell|email|phone|bank|credit)\s+)*"
    r"(?:name|e-?mail|phone|number|address|ssn|passport|dob|birthday|salary|diagnosis|iban"
    r"|account|card|license|id)\b(?:\s+(?:number|no\.?|id|#))?\s*(?:is|are|was|=|:)",
    re.IGNORECASE,
)
_USER_STATE = re.compile(
    r"\b(?:my|our)\s+(?:balance|bills?|appointments?|prescriptions?|medications?"
    r"|subscriptions?|orders?|accounts?|invoices?|tracking|bookings?|reservations?|schedule"
    r"|calendar|inbox|emails?|messages?|files?|documents?|profile|history|salary|diagnosis"
    r"|results?)\b|\bi\s+(?:live|work|was born|have been diagnosed|owe)\b|\bcall me\b",
    re.IGNORECASE,
)
_TIME = re.compile(
    r"\b(?:today|tonight|tomorrow|yesterday|now|nowadays|currently|current|latest|recent"
    r"|recently|newest|upcoming|ongoing|real[- ]?time|breaking|trending|right now"
    r"|(?:this|last|next)\s+(?:morning|afternoon|evening|night|week|weekend|month|quarter|year"
    r"|decade|season)|at the moment|as of|these days|so far|ago|soon|weather|forecast|news"
    r"|headlines|stocks?|share price|exchange rate|scores?|standings|election|what time"
    r"|what day|what date|how old is|since|president|prime minister|ceo|chancellor|governor"
    r"|mayor|champion|richest|population|gdp|prices?|costs?|worth|market cap"
    r"|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_LEAD = re.compile(
    r"^(?:please|kindly|now|then|also|and|ok(?:ay)?|hey|hi|just|go ahead and)\b[\s,]*",
    re.IGNORECASE,
)
_FRAME = re.compile(
    r"^(?:(?:can|could|would|will)\s+you(?:\s+please)?|i\s+(?:want|need|would like|'d like)\s+you"
    r"\s+to|you\s+(?:should|must|need to)|let'?s)\s+",
    re.IGNORECASE,
)
_MUTATING_VERBS = frozenset(
    (
        "delete",
        "remove",
        "erase",
        "wipe",
        "drop",
        "truncate",
        "destroy",
        "kill",
        "terminate",
        "shutdown",
        "reboot",
        "restart",
        "format",
        "overwrite",
        "modify",
        "update",
        "edit",
        "rename",
        "move",
        "send",
        "email",
        "text",
        "message",
        "post",
        "tweet",
        "publish",
        "upload",
        "download",
        "submit",
        "transfer",
        "pay",
        "purchase",
        "buy",
        "sell",
        "order",
        "book",
        "reserve",
        "cancel",
        "subscribe",
        "unsubscribe",
        "install",
        "uninstall",
        "deploy",
        "execute",
        "run",
        "commit",
        "push",
        "merge",
        "revert",
        "grant",
        "revoke",
        "approve",
        "reject",
        "create",
        "add",
        "insert",
        "schedule",
        "remind",
        "register",
        "call",
        "dial",
        "set",
        "enable",
        "disable",
        "change",
        "replace",
        "reset",
    )
)
_MUTATING_CODE = re.compile(
    r"\b(?:drop|truncate)\s+(?:table|database|schema)\b|\bdelete\s+from\b|\binsert\s+into\b"
    r"|\bupdate\s+\w+\s+set\b|\balter\s+table\b|\brm\s+-[a-z]*r|\bsudo\b|\bchmod\b"
    r"|\bgit\s+push\b|\bcurl\b.*-X\s*(?:POST|PUT|DELETE)",
    re.IGNORECASE,
)
_MODALITY = re.compile(
    r"data:(?:image|audio|video)/|!\[[^\]]*\]\(|<(?:img|audio|video)\b"
    r"|https?://\S+\.(?:png|jpe?g|gif|webp|bmp|svg|mp3|wav|mp4|mov|pdf)\b"
    r"|[A-Za-z0-9+/]{200,}={0,2}"
    r"|\b(?:attached|this|the)\s+(?:image|picture|photo|screenshot|audio|video|pdf|recording)\b",
    re.IGNORECASE,
)
_CREATIVE = re.compile(
    r"\b(?:random|randomly|shuffle|dice|coin|surprise me|uuid|guid|poem|poetry|story|joke"
    r"|haiku|lyrics|song|brainstorm|imagine|creative|fiction|limerick|riddle|come up with"
    r"|generate a (?:name|password|number))\b",
    re.IGNORECASE,
)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _sensitive(text: str) -> str | None:
    """PII and secret detection. Returns a reason code or None."""
    if _EMAIL.search(text):
        return "pii_email"
    if _SSN.search(text):
        return "pii_ssn"
    for run in _CARD_RUN.finditer(text):
        digits = re.sub(r"\D", "", run.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            return "pii_card"
    if _SECRET.search(text):
        return "secret_token"
    for run in _PHONE_RUN.finditer(text):
        if sum(c.isdigit() for c in run.group()) >= 8:
            return "pii_number"
    if _USER_DECL.search(text) or _USER_STATE.search(text):
        return "user_specific"
    return None


def _is_mutating(text: str) -> bool:
    if _MUTATING_CODE.search(text):
        return True
    for sentence in re.split(r"[.!?;\n]+", text):
        s = sentence.strip()
        previous = None
        while s != previous:
            previous = s
            s = _LEAD.sub("", s).strip()
        s = _FRAME.sub("", s).strip()
        first = re.match(r"[A-Za-z]+", s)
        if first and first.group().lower() in _MUTATING_VERBS:
            return True
    return False


# --- request eligibility -----------------------------------------------------


def check_request(inp: CacheInput) -> GuardDecision:
    """May this request touch the cache at all? Called before lookup, before write and
    before serve. The first failing rule wins, in a fixed order, so reasons are stable."""
    if inp.resolved_model.startswith("unresolved:"):
        return _no("unresolved_model")
    if inp.temperature > 0.0:
        return _no("creative_sampling")
    if inp.tools is not None:
        return _no("tools")
    if not user_text(inp).strip():
        return _no("empty")
    raw = all_text(inp)
    if len(raw) > MAX_REQUEST_CHARS:
        return _no("too_long")
    text = unicodedata.normalize("NFKC", raw)
    problem = _unicode_problem(text)
    if problem:
        return _no(problem)
    if _MODALITY.search(raw):
        return _no("unsupported_modality")
    sensitive = _sensitive(text)
    if sensitive:
        return _no(sensitive)
    if _TIME.search(text):
        return _no("time_sensitive")
    if _is_mutating(text):
        return _no("mutating")
    if _CREATIVE.search(text):
        return _no("creative_or_random")
    return _OK


def check_response(text: str, response_format: str | None) -> GuardDecision:
    """May this output be written to, or served from, the cache?"""
    if not text.strip():
        return _no("empty_response")
    if len(text) > MAX_RESPONSE_CHARS:
        return _no("response_too_long")
    sensitive = _sensitive(unicodedata.normalize("NFKC", text))
    if sensitive in {"pii_email", "pii_ssn", "pii_card", "secret_token", "pii_number"}:
        return _no(sensitive)
    invalid = validate_output(text, response_format)
    if invalid:
        return _no(invalid)
    return _OK


# --- semantic eligibility ----------------------------------------------------


@dataclass(frozen=True)
class SemanticGate:
    allowed: bool
    reason: str
    task: str = ""


def check_semantic(
    inp: CacheInput,
    *,
    opted_in: frozenset[str],
    tasks: Mapping[str, str],
    max_query_chars: int = MAX_SEMANTIC_QUERY_CHARS,
) -> SemanticGate:
    """Semantic reuse is opt-in, stateless, single-user text under a fixed allowlisted
    system prompt. Anything else is exact-only (or bypassed by `check_request`)."""
    if inp.tenant_scope not in opted_in:
        return SemanticGate(False, "semantic_not_opted_in")
    roles = [r for r, _ in inp.messages]
    if roles.count("user") != 1 or "assistant" in roles or roles.count("system") != 1:
        return SemanticGate(False, "semantic_not_stateless")
    if roles != ["system", "user"]:
        return SemanticGate(False, "semantic_not_stateless")
    task = tasks.get(text_digest(system_text(inp)))
    if task is None:
        return SemanticGate(False, "semantic_system_not_allowlisted")
    query = user_text(inp)
    if len(query) > max_query_chars:
        return SemanticGate(False, "semantic_query_too_long")
    # Whitespace can change meaning (indentation in code, a trailing newline). Embeddings and
    # NLI both ignore it, so any query whose whitespace is not already canonical single
    # spaces is exact-only: a different layout must never be served another layout's answer.
    if query != " ".join(query.split()) or "```" in query:
        return SemanticGate(False, "semantic_whitespace_sensitive")
    return SemanticGate(True, "semantic_allowed", task)


# --- output validation (deterministic, no new dependency) --------------------

_ANNOTATIONS = frozenset(
    {"title", "description", "$schema", "name", "strict", "default", "examples", "$id"}
)
_SUPPORTED = _ANNOTATIONS | {
    "type", "properties", "required", "items", "enum", "const", "additionalProperties",
    "minLength", "maxLength", "minimum", "maximum", "minItems", "maxItems",
}  # fmt: skip


class _Unverifiable(Exception):
    """The schema uses something this subset validator does not implement."""


def _type_ok(value: object, kind: str) -> bool:
    checks = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if kind not in checks:
        raise _Unverifiable
    return bool(checks[kind](value))


def _validate(value: object, schema: object) -> bool:
    if not isinstance(schema, dict):
        raise _Unverifiable
    if set(schema) - _SUPPORTED:
        raise _Unverifiable
    kind = schema.get("type")
    if kind is not None:
        kinds = kind if isinstance(kind, list) else [kind]
        if not any(_type_ok(value, str(k)) for k in kinds):
            return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if "const" in schema and value != schema["const"]:
        return False
    return _validate_nested(value, schema)


def _bound(schema: dict[str, object], key: str, default: float) -> float:
    raw = schema.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise _Unverifiable
    return float(raw)


def _validate_nested(value: object, schema: dict[str, object]) -> bool:
    if isinstance(value, dict):
        props = schema.get("properties")
        props = props if isinstance(props, dict) else {}
        required = schema.get("required", [])
        if not isinstance(required, list) or any(k not in value for k in required):
            return False
        if schema.get("additionalProperties") is False and set(value) - set(props):
            return False
        return all(_validate(v, props[k]) for k, v in value.items() if k in props)
    if isinstance(value, list):
        n = len(value)
        if n < _bound(schema, "minItems", 0) or n > _bound(schema, "maxItems", n):
            return False
        item = schema.get("items")
        return all(_validate(v, item) for v in value) if item is not None else True
    if isinstance(value, str):
        n = len(value)
        return _bound(schema, "minLength", 0) <= n <= _bound(schema, "maxLength", n)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return _bound(schema, "minimum", value) <= value <= _bound(schema, "maximum", value)
    return True


def validate_output(text: str, response_format: str | None) -> str | None:
    """Re-check an output against the CURRENT schema. None means valid; otherwise a code.

    This is the cache's own deterministic recheck, run on write and again on serve, so a
    stored entry is treated as untrusted input. It implements a documented subset of JSON
    Schema and fails closed on anything it cannot check."""
    if response_format is None:
        return None
    try:
        fmt = json.loads(response_format)
        instance = json.loads(text)
    except ValueError:
        return "output_not_json"
    if fmt.get("type") == "json_object":
        return None if isinstance(instance, dict) else "output_not_object"
    wrapper = fmt.get("json_schema")
    if not isinstance(wrapper, dict):
        return "output_schema_unverifiable"
    schema = wrapper.get("schema", wrapper)
    try:
        return None if _validate(instance, schema) else "output_schema_violation"
    except _Unverifiable:
        return "output_schema_unverifiable"
