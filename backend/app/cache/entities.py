"""Entity guard for approximate cache hits (J02, step 2).

Two texts that embed close together can still differ in exactly the tokens that decide the
answer: a number, a unit, a date, an identifier, a path, an operator, a negation. This module
pulls those out of each text IN ORDER and compares them. Any difference rejects the
candidate, and so does any text it cannot extract from with confidence (`extract` returns
None): fail closed, never guess.

It is deliberately strict. A true paraphrase that reorders two entities, or swaps "enable"
for "turn on", is rejected here, and that cost shows up honestly as lower paraphrase recall.
English only; anything else is "uncertain".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from app.cache import lexicon as lx

MAX_CHARS = 1000


@dataclass(frozen=True)
class Entities:
    numbers: tuple[str, ...]
    units: tuple[str, ...]
    dates: tuple[str, ...]
    operators: tuple[str, ...]
    negation: int
    actions: frozenset[str]
    identifiers: tuple[str, ...]
    code: tuple[str, ...]
    paths: tuple[str, ...]
    proper: tuple[str, ...]
    content: tuple[str, ...]


_Hit = tuple[int, str]


def _take(pattern: re.Pattern[str], text: str, group: int = 0) -> tuple[list[_Hit], str]:
    """Collect matches with their positions, then blank them out in place so later passes
    cannot see them again and positions stay valid."""
    hits = [(m.start(), m.group(group)) for m in pattern.finditer(text)]
    return hits, pattern.sub(lambda m: " " * len(m.group()), text)


def _vals(hits: list[_Hit]) -> tuple[str, ...]:
    return tuple(v for _, v in sorted(hits))


_EXT = (
    "py js ts tsx jsx json yaml yml toml md txt csv sql sh bash c cpp h hpp rs go java rb php "
    "html css xml ini cfg conf log exe dll so lock png jpg gif pdf zip tar gz"
).replace(" ", "|")
_URL = re.compile(r"https?://[^\s)\]>]+")
_PATH = re.compile(
    r"(?<![\w/])~?(?:/[\w.@+-]+)+/?|[A-Za-z]:\\[^\s]*|(?<![\w/])\.{1,2}/[\w./@+-]+"
    rf"|\b[\w-]+(?:/[\w.-]+){{2,}}|\b[\w-]+\.(?:{_EXT})\b"
)
_CODE_SPAN = re.compile(r"`([^`\n]+)`|\"([^\"\n]+)\"|(?<!\w)'([^'\n]{1,60})'(?!\w)")
_DATE = re.compile(
    r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]m)?\b",
    re.IGNORECASE,
)
_UUID_HEX = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b|\b0x[0-9a-f]+\b",
    re.IGNORECASE,
)
_VERSION = re.compile(r"\bv?\d+(?:\.\d+){2,}[\w.-]*\b", re.IGNORECASE)
_MIXED_ID = re.compile(r"(?<![\w.])[A-Za-z]+[-_]?\d[\w.-]*(?![\w])|#\d+\b")
_FUNC = re.compile(r"\b\w+\(\)")
_DOTTED = re.compile(r"\b[A-Za-z_]\w+(?:\.[A-Za-z_]\w+)+\b")
_SNAKE = re.compile(r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b")
_CAMEL = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,}[A-Za-z0-9]*\b")
_NUMBER = re.compile(
    r"(?<![\w.])(?:(?P<cur>[$€£¥])\s*)?(?P<neg>(?<![\w)\]])-)?"
    r"(?P<val>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
)
_UNIT_AFTER = re.compile(r"(?P<sp>\s?)(?P<u>%|°[CcFf]?|[A-Za-z]+)")
_ORDINAL = frozenset({"st", "nd", "rd", "th"})
_OPERATOR_WORDS = re.compile(
    r"\b(?:(?P<ge>greater than or equal to|no less than|at least)"
    r"|(?P<le>less than or equal to|no more than|at most)"
    r"|(?P<gt>greater than|more than|larger than|bigger than|exceeds?)"
    r"|(?P<lt>less than|fewer than|smaller than)"
    r"|(?P<eq>equal to|equals|is the same as)"
    r"|(?P<plus>plus)|(?P<minus>minus|subtract(?:ed)?)"
    r"|(?P<times>times|multiplied by)|(?P<div>divided by))\b",
    re.IGNORECASE,
)
_OP_SYMBOL = {
    "ge": ">=", "le": "<=", "gt": ">", "lt": "<", "eq": "=", "plus": "+", "minus": "-",
    "times": "*", "div": "/",
}  # fmt: skip
_OPERATOR_SYMBOLS = re.compile(
    r"==|!=|<=|>=|->|=>|&&|\|\||\*\*|<<|>>|[<>=^%]|(?<=\s)[-+*/](?=\s)|(?<=\d)[+*/](?=\d)"
)
# Content words, plus single-letter variables (x, B, i) but not the article "a" or pronoun "I".
_CONTENT = re.compile(r"[A-Za-z]{2,}|(?<![\w'])(?:[b-zB-HJ-Z]|(?<=\S\s)A)(?![\w'])")
_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")


def _canonical_number(raw: str, negative: bool) -> str | None:
    try:
        value = Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return None
    text = format(value.normalize(), "f")
    return f"-{text}" if negative and value != 0 else text


def _numbers_and_units(text: str) -> tuple[list[_Hit], list[_Hit], str] | None:
    numbers: list[_Hit] = []
    units: list[_Hit] = []
    spans: list[tuple[int, int]] = []
    for m in _NUMBER.finditer(text):
        val = _canonical_number(m.group("val"), bool(m.group("neg")))
        if val is None:
            return None
        end = m.end()
        unit = lx.CURRENCY_SYMBOL.get(m.group("cur") or "", "")
        after = _UNIT_AFTER.match(text, end)
        if after:
            word = after.group("u").lower()
            attached = after.group("sp") == ""
            if word == "%":
                unit, end = "%", after.end()
            elif word.startswith("°"):
                unit, end = "deg" + word[1:], after.end()
            elif word in lx.UNIT_WORD or (attached and word in lx.UNIT_ATTACHED):
                unit, end = lx.UNIT_ATTACHED[word], after.end()
            elif attached and word in _ORDINAL:
                unit, end = "ord", after.end()
        numbers.append((m.start(), f"{val}|{unit}"))
        if unit:
            units.append((m.start(), unit))
        spans.append((m.start(), end))
    out = list(text)
    for a, b in spans:
        out[a:b] = " " * (b - a)
    return numbers, units, "".join(out)


def _number_words(lowered: str) -> tuple[list[_Hit], str]:
    """Spelled-out numbers: 'ten', 'twenty five', 'two hundred'."""
    hits: list[_Hit] = []
    out = list(lowered)
    words = list(re.finditer(r"[a-z]+", lowered))
    i = 0
    while i < len(words):
        w = words[i].group()
        if w not in lx.NUMBER_WORDS and w not in lx.MULTIPLIERS:
            i += 1
            continue
        total, current, start, last = 0, 0, words[i].start(), i
        while i < len(words):
            w = words[i].group()
            gap = lowered[words[last].end() : words[i].start()] if i > last else ""
            if i > last and gap.strip(" -"):
                break
            if w in lx.NUMBER_WORDS:
                current += lx.NUMBER_WORDS[w]
            elif w in lx.MULTIPLIERS:
                mult = lx.MULTIPLIERS[w]
                if mult == 100:
                    current = max(current, 1) * 100
                else:
                    total += max(current, 1) * mult
                    current = 0
            else:
                break
            last = i
            i += 1
        hits.append((start, f"{total + current}|"))
        for a in range(start, words[last].end()):
            out[a] = " "
    return hits, "".join(out)


def _proper_nouns(text: str) -> tuple[str, ...]:
    found: list[str] = []
    for m in _WORD.finditer(text):
        raw = m.group().replace("’", "'")
        word = raw[:-2] if raw.endswith("'s") else raw
        if len(word) < 2 or not word[0].isupper() or word.isupper() or word in {"I", "I'm", "I'd"}:
            continue
        prefix = text[: m.start()].rstrip(" \"'(")
        initial = prefix == "" or prefix[-1] in ".!?:\n"
        if initial and word.lower() in lx.STOPWORDS_INITIAL:
            continue
        found.append(word.lower())
    return tuple(found)


def _uncertain(raw: str) -> bool:
    if len(raw) > MAX_CHARS or raw.count("`") % 2 or raw.count('"') % 2:
        return True
    for ch in raw:
        cat = unicodedata.category(ch)
        if cat in {"Cf", "Co", "Cn", "Cs"} or (cat == "Cc" and ch not in "\n\r\t"):
            return True
        if cat[0] == "L" and not unicodedata.name(ch, "").startswith("LATIN"):
            return True
        if cat == "Nd" and ord(ch) > 127:
            return True
    return False


def extract(text: str) -> Entities | None:
    """Ordered entities of a text, or None when extraction cannot be trusted."""
    raw = unicodedata.normalize("NFKC", text)
    raw = raw.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    if _uncertain(raw):
        return None
    s = raw
    urls, s = _take(_URL, s)
    paths, s = _take(_PATH, s)
    spans = [
        (m.start(), next(g for g in m.groups() if g is not None)) for m in _CODE_SPAN.finditer(s)
    ]
    s = _CODE_SPAN.sub(lambda m: " " * len(m.group()), s)
    dates, s = _take(_DATE, s)
    ids: list[_Hit] = []
    for pat in (_UUID_HEX, _VERSION, _MIXED_ID):
        hits, s = _take(pat, s)
        ids += hits
    code: list[_Hit] = list(spans)
    for pat in (_FUNC, _DOTTED, _SNAKE, _CAMEL):
        hits, s = _take(pat, s)
        code += hits
    acr, s = _take(_ACRONYM, s)
    ids += acr
    parsed = _numbers_and_units(s)
    if parsed is None:
        return None
    numbers, units, s = parsed
    if any(ch.isdigit() for ch in s):
        return None  # a digit nothing accounted for: uncertain, so reject
    lowered = s.lower()
    word_nums, lowered = _number_words(lowered)
    numbers += word_nums
    ops: list[_Hit] = []
    for m in _OPERATOR_WORDS.finditer(lowered):
        ops.append((m.start(), _OP_SYMBOL[m.lastgroup or ""]))
    lowered = _OPERATOR_WORDS.sub(lambda m: " " * len(m.group()), lowered)
    ops += [(m.start(), m.group()) for m in _OPERATOR_SYMBOLS.finditer(lowered)]
    tokens = re.findall(r"[a-z]+", lowered.replace("n't", " not"))
    for m in re.finditer(r"[a-z]+", lowered):
        if m.group() in lx.UNIT_WORD:
            units.append((m.start(), lx.UNIT_WORD[m.group()]))
    date_words = [
        (m.start(), m.group().lower())
        for m in _WORD.finditer(s)
        if m.group().lower() in lx.MONTHS + lx.WEEKDAYS and m.group()[0].isupper()
    ]
    month_names = {w for _, w in date_words}
    proper = tuple(p for p in _proper_nouns(s) if p not in month_names)
    return Entities(
        numbers=tuple(v for _, v in sorted(numbers)),
        units=_vals(units),
        dates=_vals(dates + date_words),
        operators=_vals(ops),
        negation=sum(1 for t in tokens if t in lx.NEGATIONS),
        actions=frozenset(lx.ACTION_LABEL[t] for t in tokens if t in lx.ACTION_LABEL),
        identifiers=_vals(ids),
        code=_vals(code),
        paths=_vals(urls + paths),
        proper=proper,
        content=tuple(
            w.lower()
            for w in _CONTENT.findall(re.sub(r"'s\b", " ", s))
            if w.lower() not in lx.STOPWORDS_INITIAL and w.lower() not in lx.NEGATIONS
        ),
    )


_ORDER = (
    "numbers", "units", "dates", "operators", "negation", "identifiers", "code", "paths", "proper",
)  # fmt: skip


def _action_mismatch(a: Entities, b: Entities) -> bool:
    for family in {lx.FAMILY_OF[x] for x in a.actions & lx.FAMILY_OF.keys()}:
        mine = {x for x in a.actions if lx.FAMILY_OF.get(x) == family}
        theirs = {x for x in b.actions if lx.FAMILY_OF.get(x) == family}
        if theirs and mine != theirs:
            return True
    return False


def mismatch(a: Entities, b: Entities) -> str | None:
    """The first entity class on which two texts disagree, as a stable reason code."""
    for name in _ORDER[:5]:
        if getattr(a, name) != getattr(b, name):
            return f"entity_{name}"
    if _action_mismatch(a, b) or _action_mismatch(b, a):
        return "entity_actions"
    for name in _ORDER[5:]:
        if getattr(a, name) != getattr(b, name):
            return f"entity_{name}"
    # The same content words in a different order can flip an asymmetric relation
    # ("is a dog a mammal" versus "is a mammal a dog"). Embeddings are blind to word order
    # and NLI on questions is unreliable there, so this is rejected outright.
    if a.content != b.content and sorted(a.content) == sorted(b.content):
        return "entity_word_order"
    return None
