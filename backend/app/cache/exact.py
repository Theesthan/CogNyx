"""The exact cache (J02): bounded, TTL'd, tenant-walled, kill-switchable.

Hits require byte-identical canonical input under the same tenant (see keys.py). Every
entry is treated as untrusted on read: its integrity hash, tenant, metadata, eligibility and
output schema are all re-checked before it is served. Entries hold the answer text and
minimal metadata only; the prompt is never stored and no text is ever logged.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace

from app.cache.guard import check_request, check_response
from app.cache.keys import CacheContext, CacheInput, build_input, exact_key, text_digest
from app.cache.serving import ReasonCounter, ServedLookup
from app.schemas import CacheVerdict, ChatCompletionRequest

log = logging.getLogger("cognyx.cache.exact")


@dataclass(frozen=True)
class _Entry:
    text: str
    text_sha256: str
    tenant: str
    alias: str
    resolved_model: str
    model_revision: str
    policy_version: str
    system_version: str
    epoch: str
    execution_mode: str
    schema: str | None
    expires: float


class ExactCache:
    def __init__(
        self,
        ctx: CacheContext,
        *,
        ttl_s: float = 3600.0,
        max_entries: int = 1024,
        max_per_tenant: int = 256,
        clock: Callable[[], float] = time.monotonic,
        enabled: bool = True,
    ) -> None:
        self.ctx = ctx
        self._ttl = ttl_s
        self._max = max_entries
        self._max_tenant = max_per_tenant
        self._clock = clock
        self._enabled = enabled
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._by_tenant: dict[str, OrderedDict[str, None]] = {}
        self.reasons = ReasonCounter()

    # --- controls ------------------------------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        """The kill switch. Disabled means every lookup misses and nothing is written."""
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def size(self) -> int:
        return len(self._entries)

    def size_for(self, tenant: str) -> int:
        return len(self._by_tenant.get(tenant, ()))

    def clear(self) -> None:
        self._entries.clear()
        self._by_tenant.clear()

    def delete_tenant(self, tenant: str) -> int:
        keys = list(self._by_tenant.get(tenant, ()))
        for key in keys:
            self._drop(key)
        return len(keys)

    def purge_stale(self, ctx: CacheContext) -> int:
        """Adopt a new context and drop every entry made under an older model, policy,
        system prompt version, epoch or execution mode."""
        stale = [
            k
            for k, e in self._entries.items()
            if (e.policy_version, e.model_revision, e.system_version, e.epoch, e.execution_mode)
            != (
                ctx.policy_version,
                ctx.model_revision,
                ctx.system_prompt_version,
                ctx.freshness_epoch,
                ctx.execution_mode,
            )
            or ctx.resolve(e.alias) != e.resolved_model
        ]
        for key in stale:
            self._drop(key)
        self.ctx = ctx
        return len(stale)

    def invalidate_schema(self, response_format: str) -> int:
        doomed = [k for k, e in self._entries.items() if e.schema == response_format]
        for key in doomed:
            self._drop(key)
        return len(doomed)

    # --- core ----------------------------------------------------------------

    def _drop(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        bucket = self._by_tenant.get(entry.tenant)
        if bucket is not None:
            bucket.pop(key, None)
            if not bucket:
                del self._by_tenant[entry.tenant]

    def _verdict(
        self, started: float, reason: str, hit: bool = False, provenance: str | None = None
    ) -> CacheVerdict:
        self.reasons.record(reason)
        return CacheVerdict(
            hit=hit,
            kind="exact" if hit else None,
            reason=reason,
            candidate_score=1.0 if hit else None,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            provenance=provenance,
        )

    def _miss(self, started: float, reason: str) -> ServedLookup:
        return ServedLookup(self._verdict(started, reason), stage="exact")

    async def lookup_input(self, inp: CacheInput) -> ServedLookup:
        started = time.perf_counter()
        if not self._enabled:
            return self._miss(started, "kill_switch")
        decision = check_request(inp)
        if not decision.eligible:
            return self._miss(started, f"bypass:{decision.reason}")
        key = exact_key(inp)
        entry = self._entries.get(key)
        if entry is None:
            return self._miss(started, "exact_miss")
        if self._clock() >= entry.expires:
            self._drop(key)
            return self._miss(started, "expired")
        problem = self._untrusted_read_check(entry, inp)
        if problem:
            self._drop(key)
            return self._miss(started, problem)
        self._entries.move_to_end(key)
        self._by_tenant[entry.tenant].move_to_end(key)
        return ServedLookup(
            self._verdict(started, "exact_hit", hit=True, provenance=f"exact:{key[:12]}"),
            text=entry.text,
            stage="exact",
            entry_mode=entry.execution_mode,
        )

    @staticmethod
    def _untrusted_read_check(entry: _Entry, inp: CacheInput) -> str | None:
        """Everything about a stored entry is re-verified: it may have been corrupted,
        forged or made under a policy that no longer applies."""
        if entry.tenant != inp.tenant_scope:
            return "scope_mismatch"
        if text_digest(entry.text) != entry.text_sha256:
            return "integrity_failed"
        if (
            entry.resolved_model != inp.resolved_model
            or entry.model_revision != inp.model_revision
            or entry.policy_version != inp.policy_version
            or entry.system_version != inp.system_version
            or entry.epoch != inp.epoch
            or entry.execution_mode != inp.execution_mode
            or entry.schema != inp.response_format
        ):
            return "stale_metadata"
        served = check_response(entry.text, inp.response_format)
        if not served.eligible:
            return f"revalidation_failed:{served.reason}"
        return None

    async def store_input(self, inp: CacheInput, text: str) -> bool:
        if not self._enabled:
            self.reasons.record("store_kill_switch")
            return False
        decision = check_request(inp)
        if not decision.eligible:
            self.reasons.record(f"store_bypass:{decision.reason}")
            return False
        verdict = check_response(text, inp.response_format)
        if not verdict.eligible:
            self.reasons.record(f"store_bypass:{verdict.reason}")
            return False
        key = exact_key(inp)
        self._drop(key)
        self._entries[key] = _Entry(
            text=text,
            text_sha256=text_digest(text),
            tenant=inp.tenant_scope,
            alias=inp.alias,
            resolved_model=inp.resolved_model,
            model_revision=inp.model_revision,
            policy_version=inp.policy_version,
            system_version=inp.system_version,
            epoch=inp.epoch,
            execution_mode=inp.execution_mode,
            schema=inp.response_format,
            expires=self._clock() + self._ttl,
        )
        bucket = self._by_tenant.setdefault(inp.tenant_scope, OrderedDict())
        bucket[key] = None
        while len(bucket) > self._max_tenant:
            self._drop(next(iter(bucket)))
        while len(self._entries) > self._max:
            self._drop(next(iter(self._entries)))
        self.reasons.record("stored")
        log.debug("exact store ok key=%s", key[:12])
        return True

    # --- CacheBackend protocol, plus the serving extension -------------------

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
        inp = build_input(request, tenant_scope, self.ctx, locale=locale)
        return await self.store_input(inp, response_text)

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

    # --- test hooks (never used by production code) --------------------------

    def tamper_for_test(
        self,
        key: str,
        *,
        text: str | None = None,
        tenant: str | None = None,
        rehash: bool = False,
    ) -> None:
        entry = self._entries[key]
        new_text = entry.text if text is None else text
        self._entries[key] = replace(
            entry,
            text=new_text,
            text_sha256=text_digest(new_text) if rehash else entry.text_sha256,
            tenant=entry.tenant if tenant is None else tenant,
        )

    def entry_for_test(self, key: str) -> _Entry | None:
        return self._entries.get(key)
