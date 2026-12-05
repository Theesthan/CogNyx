"""Prompt-cache diagnosis: is the cache actually hitting, and if not, which byte broke it?

A controlled study of long-horizon agentic tasks measured prompt caching at 41 to 80% of
API cost, larger and far safer than model routing, because the model and the tokens are
identical either way. The failure mode is silent: one value that changes per request (a
timestamp, a session id, an unsorted tool list) invalidates the whole cached prefix,
nothing errors, and the bill just stays high.

A gateway sees every request, so it can measure the hit rate against its denominator and
point at the offset where two otherwise-identical prefixes diverged.

Everything here is pure: no I/O, no model, no network.

Two project rules shape the output:

- No rate without its numerator and denominator, and an empty sample set reports no rate
  at all rather than a confident zero (.claude/rules/honest-metrics.md).
- No raw prompt text by default. An invalidator reports WHERE the prefixes diverged; the
  text itself only when an operator opts in, and credential-redacted even then
  (.claude/rules/tenant-isolation.md).
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from app.analytics.reports import DEFAULT_PRICE_TABLE, PriceTable
from app.auth import redact_secrets

_EXCERPT_CHARS = 40

# Masked when deciding whether two prefixes are "the same but for a varying value". Kept
# deliberately narrow: masking more would start calling genuinely different prompts equal.
_MASKS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
        ),
        "<uuid>",
    ),
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?(\.\d+)?Z?"), "<timestamp>"),
    (re.compile(r"\d+"), "<n>"),
)


@dataclass(frozen=True)
class CacheObservation:
    """One provider call's prompt-cache behaviour, as the provider reported it.

    `cache_read_tokens` is a SUBSET of `input_tokens`, never an addition to it: both
    OpenAI and Anthropic count cached tokens inside the prompt total.
    """

    request_id: str
    model_id: str
    prefix: str
    input_tokens: int
    cache_read_tokens: int
    # Of the FULL prefix, filled in by the store when it caps `prefix`. Detection compares
    # digests, so capping what is RETAINED never turns into a blind spot.
    prefix_digest: str = ""


@dataclass(frozen=True)
class Invalidator:
    """Two requests whose prefixes are the same but for a varying value, neither cached."""

    model_id: str
    request_ids: tuple[str, str]
    # None when the prefixes are identical within the retained window and diverge beyond
    # it: still a varying prefix, with no offset to give.
    first_difference_at: int | None
    wasted_input_tokens: int
    excerpt_a: str | None = field(default=None)
    excerpt_b: str | None = field(default=None)


def normalize_prefix(prefix: str) -> str:
    """Mask the values that commonly vary per request, so two prefixes that differ ONLY by
    them compare equal. UUIDs and timestamps first, then bare digits."""
    out = prefix
    for pattern, replacement in _MASKS:
        out = pattern.sub(replacement, out)
    return out


def stable_prefix(messages: Sequence[dict[str, str]]) -> str:
    """The head of a conversation that SHOULD stay byte-identical between requests.

    The leading system messages and nothing else: everything after them legitimately
    varies per turn, so including it would call every request a new prefix.
    """
    head: list[str] = []
    for message in messages:
        if message.get("role") != "system":
            break
        head.append(message.get("content", ""))
    return "\n".join(head)


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": (numerator / denominator) if denominator else None,
    }


def _savings_usd(model_id: str, cached_tokens: int, table: PriceTable) -> float | None:
    """What those cached tokens saved against paying full input rate for them.

    The cache-read rate comes from the PINNED price table, which already carries it, so
    there is one source of pricing truth. A model with no published read rate reports
    None: an unknown saving is never 0.0.
    """
    price = table.models.get(model_id)
    if price is None or price.cached_input_per_mtok is None:
        return None
    return cached_tokens * (price.input_per_mtok - price.cached_input_per_mtok) / 1_000_000


def cache_report(
    observations: Iterable[CacheObservation], table: PriceTable = DEFAULT_PRICE_TABLE
) -> dict[str, Any]:
    """Hit rate and modelled savings, overall and per model.

    Models are never pooled into one rate: prices differ and each model has its own cache
    namespace, so a blended number would describe nothing.
    """
    rows = list(observations)
    by_model: dict[str, list[CacheObservation]] = {}
    for row in rows:
        by_model.setdefault(row.model_id, []).append(row)

    total_input = sum(r.input_tokens for r in rows)
    total_cached = sum(r.cache_read_tokens for r in rows)
    per_model_savings = [
        _savings_usd(model, sum(r.cache_read_tokens for r in rs), table)
        for model, rs in by_model.items()
    ]
    savings = (
        None
        if any(s is None for s in per_model_savings)
        else sum(s or 0.0 for s in per_model_savings)
    )
    return {
        "n": len(rows),
        "input_tokens": total_input,
        "cached_input_tokens": total_cached,
        "hit_rate": _rate(total_cached, total_input),
        # One unpriced model poisons the total rather than silently under-reporting it.
        "modeled_savings_usd": savings,
        "by_model": {
            model: {
                "n": len(rs),
                "hit_rate": _rate(
                    sum(r.cache_read_tokens for r in rs), sum(r.input_tokens for r in rs)
                ),
                "modeled_savings_usd": _savings_usd(
                    model, sum(r.cache_read_tokens for r in rs), table
                ),
            }
            for model, rs in by_model.items()
        },
        "note": (
            "A cache read is a subset of the input tokens, not an addition. Savings are "
            "modeled from published rates, not billed amounts."
        ),
    }


def _first_difference(a: str, b: str) -> int | None:
    """None when the retained heads are identical: they diverge past the window."""
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else limit


def find_invalidators(
    observations: Sequence[CacheObservation], *, reveal_text: bool = False
) -> list[Invalidator]:
    """Pairs of requests whose prefixes are the same but for a varying value, where the
    second one read nothing from cache.

    What is deliberately NOT reported:

    - identical prefixes that still miss. That is a different problem (a prefix below the
      minimum cacheable size, an expired TTL, a tool set changing upstream), and calling it
      a varying prefix would send an operator hunting for a byte that does not exist;
    - genuinely different prompts, which SHOULD have different caches.

    Ordered by wasted input tokens, so the most expensive offender is first.
    """
    groups: dict[tuple[str, str], list[CacheObservation]] = {}
    for row in observations:
        groups.setdefault((row.model_id, normalize_prefix(row.prefix)), []).append(row)

    found: list[Invalidator] = []
    for (model_id, _), rows in groups.items():
        # Keyed by the digest of the FULL prefix, not the retained head, so a pair that
        # diverges beyond the window is still seen as two different prefixes.
        distinct = {(r.prefix_digest or r.prefix): r for r in rows}
        if len(distinct) < 2:
            continue  # same bytes: not a varying prefix, whatever the hit rate was
        first, second = list(distinct.values())[:2]
        if second.cache_read_tokens > 0:
            continue  # it varies and still caches: not what is costing money
        at = _first_difference(first.prefix, second.prefix)
        found.append(
            Invalidator(
                model_id=model_id,
                request_ids=(first.request_id, second.request_id),
                first_difference_at=at,
                wasted_input_tokens=second.input_tokens,
                # No offset means the heads matched, so there is nothing to excerpt.
                excerpt_a=_excerpt(first.prefix, at) if reveal_text and at is not None else None,
                excerpt_b=_excerpt(second.prefix, at) if reveal_text and at is not None else None,
            )
        )
    return sorted(found, key=lambda i: i.wasted_input_tokens, reverse=True)


def _excerpt(prefix: str, at: int) -> str:
    """A bounded window around the divergence, credential-redacted. Opt-in only."""
    return redact_secrets(prefix[at : at + _EXCERPT_CHARS])


class CacheObservationStore:
    """A bounded, in-memory ring of recent observations.

    Retention is a real decision, so it is stated rather than implied: an observation holds
    the request's system prompt, because finding the byte that broke the cache means
    comparing two prefixes character by character. That text is never written to disk and
    never logged. It is capped at `maxlen` entries, and `enabled=False` records nothing at
    all, which is what COGNYX_CACHE_DIAGNOSTICS=off selects.

    Safe to call from any thread: a busy gateway records from the request path.
    """

    def __init__(
        self, maxlen: int = 500, *, enabled: bool = True, head_chars: int = 4096
    ) -> None:
        self._rows: deque[CacheObservation] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._head_chars = head_chars
        self.enabled = enabled

    def record(self, observation: CacheObservation) -> None:
        """Capping happens HERE, at the one choke point, so no caller can retain more by
        passing more. The digest is taken of the full prefix before it is trimmed."""
        if not self.enabled:
            return
        full = observation.prefix
        stored = replace(
            observation,
            prefix=full[: self._head_chars],
            prefix_digest=observation.prefix_digest
            or hashlib.sha256(full.encode("utf-8")).hexdigest(),
        )
        with self._lock:
            self._rows.append(stored)

    def snapshot(self) -> list[CacheObservation]:
        with self._lock:
            return list(self._rows)
