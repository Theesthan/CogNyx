"""Cache seam (U0 frozen). Track A implements the real backends behind this protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.schemas import CacheVerdict, ChatCompletionRequest


@runtime_checkable
class CacheBackend(Protocol):
    """Eligibility is the backend's job, checked before lookup and again before write."""

    async def lookup(
        self, request: ChatCompletionRequest | None, tenant_scope: str
    ) -> CacheVerdict: ...

    async def store(
        self, request: ChatCompletionRequest, tenant_scope: str, response_text: str
    ) -> bool: ...


class NoOpCache:
    """The U0 default: always a miss, with the reason stated. A cache that cannot
    prove a hit is safe must behave exactly like this."""

    async def lookup(
        self, request: ChatCompletionRequest | None, tenant_scope: str
    ) -> CacheVerdict:
        return CacheVerdict(hit=False, reason="cache_disabled")

    async def store(
        self, request: ChatCompletionRequest, tenant_scope: str, response_text: str
    ) -> bool:
        return False
