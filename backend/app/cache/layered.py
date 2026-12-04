"""Exact first, guarded semantic second. This is the object the request path talks to."""

from __future__ import annotations

from app.cache.exact import ExactCache
from app.cache.keys import CacheContext, CacheInput, build_input
from app.cache.semantic import SemanticCache
from app.cache.serving import ServedLookup
from app.schemas import CacheVerdict, ChatCompletionRequest


class LayeredCache:
    def __init__(self, exact: ExactCache, semantic: SemanticCache | None = None) -> None:
        self.exact = exact
        self.semantic = semantic

    @property
    def ctx(self) -> CacheContext:
        return self.exact.ctx

    # --- controls ------------------------------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        """One kill switch for both layers."""
        self.exact.set_enabled(enabled)
        if self.semantic is not None:
            self.semantic.set_enabled(enabled)

    def delete_tenant(self, tenant: str) -> int:
        removed = self.exact.delete_tenant(tenant)
        return removed + (self.semantic.delete_tenant(tenant) if self.semantic else 0)

    def purge_stale(self, ctx: CacheContext) -> int:
        removed = self.exact.purge_stale(ctx)
        return removed + (self.semantic.purge_stale(ctx) if self.semantic else 0)

    # --- input level ---------------------------------------------------------

    async def lookup_input(self, inp: CacheInput) -> ServedLookup:
        first = await self.exact.lookup_input(inp)
        if first.verdict.hit or self.semantic is None:
            return first
        # Only an eligible request that the exact layer simply did not have goes on to the
        # semantic layer. A bypass or a kill switch is final: nothing approximate runs.
        if first.verdict.reason != "exact_miss":
            return first
        return await self.semantic.lookup_input(inp)

    async def store_input(self, inp: CacheInput, text: str) -> bool:
        stored = await self.exact.store_input(inp, text)
        if self.semantic is not None:
            stored = await self.semantic.store_input(inp, text) or stored
        return stored

    # --- request level -------------------------------------------------------

    async def lookup_served(
        self, request: ChatCompletionRequest, tenant_scope: str, *, locale: str = "und"
    ) -> ServedLookup:
        return await self.lookup_input(build_input(request, tenant_scope, self.ctx, locale=locale))

    async def store_served(
        self,
        request: ChatCompletionRequest,
        tenant_scope: str,
        response_text: str,
        *,
        locale: str = "und",
    ) -> bool:
        return await self.store_input(
            build_input(request, tenant_scope, self.ctx, locale=locale), response_text
        )

    # --- the frozen CacheBackend protocol ------------------------------------

    async def lookup(
        self, request: ChatCompletionRequest | None, tenant_scope: str
    ) -> CacheVerdict:
        if request is None:
            return CacheVerdict(hit=False, reason="no_request")
        return (await self.lookup_served(request, tenant_scope)).verdict

    async def store(
        self, request: ChatCompletionRequest, tenant_scope: str, response_text: str
    ) -> bool:
        return await self.store_served(request, tenant_scope, response_text)
