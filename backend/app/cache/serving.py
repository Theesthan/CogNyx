"""What a cache hands back to the request path.

The frozen `CacheVerdict` carries no answer text, so a backend that can serve exposes
`lookup_served` returning a `ServedLookup`: the frozen verdict plus the text and which stage
did the work. This is an addition beside the frozen protocol, not a change to it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from app.cache.keys import CacheInput
from app.schemas import CacheVerdict, ChatCompletionRequest

Stage = Literal["exact", "semantic"]


@dataclass(frozen=True)
class ServedLookup:
    verdict: CacheVerdict
    text: str | None = None
    # Which stage produced the verdict, and whether a model (embedding or NLI) actually
    # ran. Compute that ran and missed is still spend and must reach the ledger.
    stage: Stage | None = None
    inference_ran: bool = False
    entry_mode: str | None = None


@runtime_checkable
class ServingCache(Protocol):
    async def lookup_served(
        self, request: ChatCompletionRequest, tenant_scope: str, *, locale: str = "und"
    ) -> ServedLookup: ...

    async def store_served(
        self,
        request: ChatCompletionRequest,
        tenant_scope: str,
        response_text: str,
        *,
        locale: str = "und",
    ) -> bool: ...


@dataclass
class ReasonCounter:
    """A low-cardinality histogram of verdict reasons (codes only, never text)."""

    _counts: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, reason: str) -> None:
        with self._lock:
            self._counts[reason] = self._counts.get(reason, 0) + 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items(), key=lambda kv: (-kv[1], kv[0])))


class InputCache(Protocol):
    """The CacheInput-level surface the adversarial harness drives directly."""

    async def lookup_input(self, inp: CacheInput) -> ServedLookup: ...

    async def store_input(self, inp: CacheInput, text: str) -> bool: ...
