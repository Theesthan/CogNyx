"""The 18 pre-route features (PRD J03). Pure, deterministic, no I/O, no model, no network.

Everything that defines a feature value is pinned here and hashed into FEATURE_SCHEMA_HASH:
the normalization, the tokenizer, every regular expression and every lexicon. Changing any of
them changes the hash, which invalidates a trained router on purpose.

Leakage rule: these features see the request text only. No provider output, no answer, no
judge score and no label-derived signal may ever be passed in. Feature 18 uses a vocabulary
fit on the TRAIN split alone (see `fit_domain_vocab`); at inference it is a fixed lookup table.

Bounds: the context is truncated to MAX_INPUT_CHARS characters and MAX_MESSAGES messages
before any feature is computed, so extraction cost is bounded whatever the caller sends.
A truncated context is flagged, and the policy treats it as out of distribution.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

NORMALIZATION_VERSION = "norm-v1"  # NFKC, CRLF/CR to LF, drop control chars except LF and TAB
TOKENIZER_VERSION = "tok-v1"  # r"\w+|[^\w\s]": a counting heuristic, not a model tokenizer
REGEX_SET_VERSION = "rx-v1"
MAX_INPUT_CHARS = 32_768
MAX_MESSAGES = 128
TAB_COLUMNS = 4
INDENT_UNIT = 4

FEATURE_NAMES: tuple[str, ...] = (
    "token_count",
    "char_count",
    "unique_token_ratio",
    "char_entropy",
    "message_count",
    "max_message_tokens",
    "fenced_code_block_count",
    "code_token_fraction",
    "bracket_nesting_max",
    "indentation_depth_max",
    "json_schema_marker_count",
    "number_count",
    "math_operator_density",
    "question_count",
    "imperative_verb_count",
    "reasoning_keyword_count",
    "step_marker_count",
    "domain_tfidf_aggregate",
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_FENCE_RE = re.compile(r"```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_JSON_RE = re.compile(
    r'json[ _-]?schema|\bjson\b|\$schema|\{\s*"[^"\n]*"\s*:'
    r'|"(?:type|properties|required|items|enum)"\s*:',
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_MATH_RE = re.compile(
    r"[+*/=^<>%×÷≤≥≠±√∑∫]"
    r"|(?<![A-Za-z])-(?![A-Za-z])"
)
_SENTENCE_START_RE = re.compile(
    r"(?:^[ \t]*|(?<=[.!?:;])[ \t]+)(?:(?:[-*+•]|\d+[.)])[ \t]+)?([A-Za-z]+)", re.MULTILINE
)
_STEP_RE = re.compile(
    r"^[ \t]*(?:[-*+•][ \t]+|\d+[.)][ \t]+|step[ \t]+\d+\b)", re.MULTILINE | re.IGNORECASE
)

IMPERATIVE_LEXICON: frozenset[str] = frozenset(
    [
        "add",
        "analyse",
        "analyze",
        "answer",
        "build",
        "calculate",
        "check",
        "choose",
        "classify",
        "compare",
        "compute",
        "convert",
        "count",
        "create",
        "debug",
        "define",
        "derive",
        "describe",
        "design",
        "determine",
        "draft",
        "edit",
        "estimate",
        "evaluate",
        "explain",
        "extract",
        "find",
        "fix",
        "format",
        "generate",
        "give",
        "identify",
        "implement",
        "list",
        "make",
        "name",
        "optimize",
        "output",
        "outline",
        "parse",
        "pick",
        "predict",
        "print",
        "produce",
        "prove",
        "provide",
        "recommend",
        "refactor",
        "remove",
        "reply",
        "respond",
        "return",
        "review",
        "rewrite",
        "select",
        "show",
        "simplify",
        "simulate",
        "solve",
        "sort",
        "state",
        "suggest",
        "summarise",
        "summarize",
        "tell",
        "translate",
        "validate",
        "write",
    ]
)
REASONING_PHRASES: tuple[str, ...] = (
    "at least",
    "at most",
    "constraint",
    "constraints",
    "derive",
    "do not",
    "don't",
    "ensure",
    "exactly",
    "given that",
    "if and only if",
    "justify",
    "maximum",
    "minimum",
    "must",
    "never",
    "only",
    "optimal",
    "prove",
    "show that",
    "step by step",
    "unless",
    "without",
)
_REASONING_RE = re.compile(
    r"\b(?:"
    + "|".join(
        r"\s+".join(map(re.escape, p.split()))
        for p in sorted(REASONING_PHRASES, key=len, reverse=True)
    )
    + r")\b",
    re.IGNORECASE,
)
CODE_LEXICON: frozenset[str] = frozenset(
    [
        "async",
        "await",
        "def",
        "elif",
        "lambda",
        "nullptr",
        "pass",
        "println",
        "printf",
        "return",
        "self",
        "struct",
        "typedef",
        "import",
        "const",
        "function",
    ]
)


# --- normalization and tokenizer ---------------------------------------------


CR, LF, CRLF = chr(13), chr(10), chr(13) + chr(10)
_CONTROL_TABLE = {
    cp: None for cp in (*range(0x20), 0x7F, *range(0x80, 0xA0)) if cp not in (0x09, 0x0A)
}  # Unicode category Cc minus TAB and LF, applied at C speed by str.translate


def normalize_text(text: str) -> str:
    """NFKC, line endings to LF, drop control characters except LF and TAB."""
    folded = unicodedata.normalize("NFKC", text)
    folded = folded.replace(CRLF, LF).replace(CR, LF)
    return folded.translate(_CONTROL_TABLE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


# --- feature 18 vocabulary ---------------------------------------------------


@dataclass(frozen=True)
class DomainVocab:
    """Document frequencies turned into idf weights. Fit on TRAIN documents only."""

    idf: dict[str, float]
    n_docs: int
    min_df: int

    def _canonical(self) -> str:
        body = {
            "idf": self.idf,
            "n_docs": self.n_docs,
            "min_df": self.min_df,
            "tokenizer_version": TOKENIZER_VERSION,
            "normalization": NORMALIZATION_VERSION,
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self._canonical().encode("utf-8")).hexdigest()

    def to_json(self) -> str:
        return json.dumps(
            {**json.loads(self._canonical()), "sha256": self.sha256},
            sort_keys=True,
            indent=1,
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, blob: str) -> DomainVocab:
        doc = json.loads(blob)
        vocab = cls(
            idf={str(k): float(v) for k, v in doc["idf"].items()},
            n_docs=int(doc["n_docs"]),
            min_df=int(doc["min_df"]),
        )
        if vocab.sha256 != doc.get("sha256"):
            msg = "domain vocabulary hash mismatch: the file was edited or is corrupt"
            raise ValueError(msg)
        return vocab


def _vocab_terms(text: str) -> set[str]:
    return {t for t in tokenize(normalize_text(text).lower()) if t[0].isalnum() and not t.isdigit()}


def fit_domain_vocab(
    train_docs: Sequence[str], min_df: int = 2, max_terms: int = 2000
) -> DomainVocab:
    """Fit on the TRAIN split only. Passing calibration or test text here is leakage."""
    df: Counter[str] = Counter()
    for doc in train_docs:
        df.update(_vocab_terms(doc))
    kept = sorted((t for t, c in df.items() if c >= min_df), key=lambda t: (-df[t], t))[:max_terms]
    n = len(train_docs)
    return DomainVocab(
        idf={t: math.log((1 + n) / (1 + df[t])) + 1.0 for t in sorted(kept)},
        n_docs=n,
        min_df=min_df,
    )


# --- extraction --------------------------------------------------------------


@dataclass(frozen=True)
class FeatureResult:
    values: tuple[float, ...]
    truncated: bool = False
    empty: bool = False
    vocab_missing: bool = False

    def as_dict(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.values, strict=True))


def _collect(messages: object) -> tuple[list[str], bool]:
    """Normalized message texts within the bounds, and whether anything was dropped."""
    if not isinstance(messages, Sequence) or isinstance(messages, str | bytes):
        return [], False
    parts: list[str] = []
    budget = MAX_INPUT_CHARS
    truncated = False
    for i, message in enumerate(messages):
        if i >= MAX_MESSAGES or budget <= 0:
            return parts, True
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        text = normalize_text(content) if isinstance(content, str) else ""
        cost = len(text) + (1 if parts else 0)
        if cost > budget:
            text = text[: max(budget - (1 if parts else 0), 0)]
            truncated = True
        budget -= len(text) + (1 if parts else 0)
        parts.append(text)
    return parts, truncated


def _code_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    fences = [m.start() for m in _FENCE_RE.finditer(text)]
    for i in range(0, len(fences), 2):
        end = fences[i + 1] + 3 if i + 1 < len(fences) else len(text)
        spans.append((fences[i], end))
    spans.extend(m.span() for m in _INLINE_CODE_RE.finditer(text))
    return spans


def _code_mask(text: str, spans: list[tuple[int, int]]) -> bytearray:
    """One byte per character, 1 inside a code span: O(1) membership per token."""
    mask = bytearray(len(text))
    for a, b in spans:
        mask[a:b] = bytes([1]) * (b - a)
    return mask


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in Counter(text).values())


def _bracket_depth(text: str) -> int:
    depth = best = 0
    for ch in text:
        if ch in "([{":
            depth += 1
            best = max(best, depth)
        elif ch in ")]}" and depth > 0:
            depth -= 1
    return best


def _indent_depth(text: str) -> int:
    best = 0
    for line in text.split("\n"):
        width = 0
        for ch in line:
            if ch == " ":
                width += 1
            elif ch == "\t":
                width += TAB_COLUMNS
            else:
                if width:
                    best = max(best, math.ceil(width / INDENT_UNIT))
                break
    return best


def extract_features(
    messages: Sequence[Mapping[str, Any]] | None, vocab: DomainVocab | None = None
) -> FeatureResult:
    parts, truncated = _collect(messages)
    text = "\n".join(parts)
    if not text.strip():
        return FeatureResult(
            values=(0.0,) * len(FEATURE_NAMES), vocab_missing=vocab is None, empty=True
        )

    starts, offset = [], 0
    for part in parts:
        starts.append(offset)
        offset += len(part) + 1
    mask = _code_mask(text, _code_spans(text))
    per_message = [0] * len(parts)
    tokens: list[str] = []
    code_tokens = 0
    owner = 0
    for m in _TOKEN_RE.finditer(text):
        while owner + 1 < len(starts) and m.start() >= starts[owner + 1]:
            owner += 1
        per_message[owner] += 1
        word = m.group()
        tokens.append(word.lower())
        if mask[m.start()] or word.lower() in CODE_LEXICON:
            code_tokens += 1
    n_tok = len(tokens)
    n_chars = len(text)
    tfidf = 0.0
    if vocab is not None and n_tok:
        tfidf = sum(c / n_tok * vocab.idf[t] for t, c in Counter(tokens).items() if t in vocab.idf)
    fences = len(_FENCE_RE.findall(text))
    values = (
        float(n_tok),
        float(n_chars),
        len(set(tokens)) / n_tok if n_tok else 0.0,
        _entropy(text),
        float(len(parts)),
        float(max(per_message)),
        float((fences + 1) // 2),
        code_tokens / n_tok if n_tok else 0.0,
        float(_bracket_depth(text)),
        float(_indent_depth(text)),
        float(len(_JSON_RE.findall(text))),
        float(len(_NUMBER_RE.findall(text))),
        len(_MATH_RE.findall(text)) / n_chars,
        float(text.count("?")),
        float(
            sum(
                1
                for m in _SENTENCE_START_RE.finditer(text)
                if m.group(1).lower() in IMPERATIVE_LEXICON
            )
        ),
        float(len(_REASONING_RE.findall(text))),
        float(len(_STEP_RE.findall(text))),
        tfidf,
    )
    return FeatureResult(values=values, truncated=truncated, vocab_missing=vocab is None)


# --- schema identity ---------------------------------------------------------


def schema_manifest() -> dict[str, object]:
    """Everything that defines a feature value. Hashed so a drift in any pattern is visible."""
    return {
        "normalization_version": NORMALIZATION_VERSION,
        "tokenizer_version": TOKENIZER_VERSION,
        "regex_set_version": REGEX_SET_VERSION,
        "features": list(FEATURE_NAMES),
        "limits": {
            "max_input_chars": MAX_INPUT_CHARS,
            "max_messages": MAX_MESSAGES,
            "tab_columns": TAB_COLUMNS,
            "indent_unit": INDENT_UNIT,
        },
        "patterns": {
            "token": _TOKEN_RE.pattern,
            "fence": _FENCE_RE.pattern,
            "inline_code": _INLINE_CODE_RE.pattern,
            "json": _JSON_RE.pattern,
            "number": _NUMBER_RE.pattern,
            "math": _MATH_RE.pattern,
            "sentence_start": _SENTENCE_START_RE.pattern,
            "step": _STEP_RE.pattern,
            "reasoning": _REASONING_RE.pattern,
        },
        "lexicons": {
            "imperative": sorted(IMPERATIVE_LEXICON),
            "reasoning": sorted(REASONING_PHRASES),
            "code": sorted(CODE_LEXICON),
        },
    }


FEATURE_SCHEMA_HASH = hashlib.sha256(
    json.dumps(schema_manifest(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
).hexdigest()
