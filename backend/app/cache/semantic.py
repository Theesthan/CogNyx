"""The guarded semantic cache (J02): the project's differentiator, built to fail closed.

A semantic hit needs ALL of the following, in order. Any failure is a miss and inference runs.

1. Kill switch on, request passes the exact-eligibility guard (`guard.check_request`).
2. Semantic eligibility: tenant opted in, stateless single-user text, a fixed system prompt
   on the task allowlist, short query (`guard.check_semantic`).
3. Hard partition filter BEFORE any nearest-neighbour search: tenant and scope, system
   prompt text and version, model and policy, generation settings, locale, task, schema,
   epoch, embedding model. Only candidates in the identical partition are even scored.
4. Cosine retrieval: exact in-memory top-k over L2-normalized MiniLM vectors, threshold 0.90.
5. Entity comparison (`entities`): numbers, units, dates, identifiers, code, paths, operators,
   negation and action markers must agree in order. Uncertain extraction rejects.
6. NLI in BOTH directions for EVERY candidate that reaches this step. There is no high-cosine
   bypass: cosine 0.99 still pays for NLI. min(entailment) must reach the entailment floor
   and contradiction must stay under its ceiling.
7. The cached answer is treated as untrusted input: integrity hash, tenant, TTL, eligibility
   and output schema are re-checked before it is returned.

Any model call that times out or raises is a miss (`*_timeout`, `*_error`), never a pass.
Entries hold the query text (needed for NLI) and the answer in memory only; nothing is logged.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.cache.embed import Embedder
from app.cache.entities import Entities, extract, mismatch
from app.cache.guard import (
    check_request,
    check_response,
    check_semantic,
)
from app.cache.keys import (
    CacheContext,
    CacheInput,
    build_input,
    partition_digest,
    text_digest,
    user_text,
)
from app.cache.nli import NliScorer
from app.cache.serving import ReasonCounter, ServedLookup
from app.schemas import CacheVerdict, ChatCompletionRequest

log = logging.getLogger("cognyx.cache.semantic")


@dataclass(frozen=True)
class SemanticPolicy:
    opted_in_tenants: frozenset[str]
    tasks: Mapping[str, str]  # sha256(system prompt text) -> task id
    retrieval_threshold: float = 0.90
    nli_min_entailment: float = 0.85
    nli_max_contradiction: float = 0.10
    top_k: int = 3
    max_query_chars: int = 400
    timeout_s: float = 2.0
    max_per_partition: int = 256
    max_partitions: int = 64
    ttl_s: float = 3600.0
    max_inflight: int = 2
    nli_frame: str = "{}"  # how a query is presented to the NLI model


@dataclass
class _Record:
    query: str
    entities: Entities
    text: str
    text_sha256: str
    tenant: str
    execution_mode: str
    schema: str | None
    expires: float


@dataclass
class _Partition:
    tenant: str
    meta: tuple[str, ...]
    alias: str
    resolved_model: str
    vectors: list[NDArray[np.float32]] = field(default_factory=list)
    records: list[_Record] = field(default_factory=list)


class _ModelFailure(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class SemanticCache:
    def __init__(
        self,
        ctx: CacheContext,
        embedder: Embedder,
        nli: NliScorer,
        policy: SemanticPolicy,
        *,
        clock: Callable[[], float] = time.monotonic,
        enabled: bool = True,
    ) -> None:
        self.ctx = ctx
        self._emb = embedder
        self._nli = nli
        self.policy = policy
        self._clock = clock
        self._enabled = enabled
        self._parts: OrderedDict[str, _Partition] = OrderedDict()
        self._gate = asyncio.Semaphore(policy.max_inflight)
        self.reasons = ReasonCounter()

    # --- controls ------------------------------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def size(self) -> int:
        return sum(len(p.records) for p in self._parts.values())

    def delete_tenant(self, tenant: str) -> int:
        doomed = [d for d, p in self._parts.items() if p.tenant == tenant]
        removed = sum(len(self._parts[d].records) for d in doomed)
        for d in doomed:
            del self._parts[d]
        return removed

    def purge_stale(self, ctx: CacheContext) -> int:
        meta = self._meta(ctx)
        doomed = [
            d
            for d, p in self._parts.items()
            if p.meta != meta or ctx.resolve(p.alias) != p.resolved_model
        ]
        removed = sum(len(self._parts[d].records) for d in doomed)
        for d in doomed:
            del self._parts[d]
        self.ctx = ctx
        return removed

    @staticmethod
    def _meta(ctx: CacheContext) -> tuple[str, ...]:
        return (
            ctx.policy_version,
            ctx.model_revision,
            ctx.system_prompt_version,
            ctx.freshness_epoch,
            ctx.execution_mode,
        )

    # --- model calls: bounded, timed out, fail closed ------------------------

    async def _model(self, fn: Callable[..., Any], arg: Any, budget: float, stage: str) -> Any:
        if self._gate.locked():
            raise _ModelFailure("semantic_busy")
        async with self._gate:
            try:
                return await asyncio.wait_for(asyncio.to_thread(fn, arg), timeout=max(budget, 0.0))
            except TimeoutError as exc:
                raise _ModelFailure(f"{stage}_timeout") from exc
            except Exception as exc:  # noqa: BLE001 - any model failure must fail closed
                log.warning("semantic %s failed: %s", stage, type(exc).__name__)
                raise _ModelFailure(f"{stage}_error") from exc

    def _frame(self, text: str) -> str:
        return self.policy.nli_frame.format(text)

    # --- lookup --------------------------------------------------------------

    def _result(
        self,
        started: float,
        reason: str,
        *,
        hit: bool = False,
        score: float | None = None,
        provenance: str | None = None,
        text: str | None = None,
        ran: bool = False,
        mode: str | None = None,
    ) -> ServedLookup:
        self.reasons.record(reason.split(";")[0])
        verdict = CacheVerdict(
            hit=hit,
            kind="semantic" if hit else None,
            reason=reason,
            candidate_score=score,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            provenance=provenance,
        )
        return ServedLookup(
            verdict, text=text, stage="semantic", inference_ran=ran, entry_mode=mode
        )

    async def lookup_input(self, inp: CacheInput) -> ServedLookup:
        started = time.perf_counter()
        if not self._enabled:
            return self._result(started, "kill_switch")
        decision = check_request(inp)
        if not decision.eligible:
            return self._result(started, f"bypass:{decision.reason}")
        gate = check_semantic(
            inp,
            opted_in=self.policy.opted_in_tenants,
            tasks=self.policy.tasks,
            max_query_chars=self.policy.max_query_chars,
        )
        if not gate.allowed:
            return self._result(started, gate.reason)
        part = self._parts.get(self._digest(inp, gate.task))
        if part is None or not part.records:
            return self._result(started, "no_candidates")
        query = user_text(inp)
        entities = extract(query)
        if entities is None:
            return self._result(started, "entity_uncertain")
        budget_end = time.monotonic() + self.policy.timeout_s
        try:
            vec = (
                await self._model(self._emb.embed, [query], budget_end - time.monotonic(), "embed")
            )[0]
        except _ModelFailure as exc:
            return self._result(started, exc.reason, ran=True)
        return await self._search(started, inp, part, query, entities, vec, budget_end)

    def _digest(self, inp: CacheInput, task: str) -> str:
        return partition_digest(inp, f"{task}|{self._emb.name}|{self._nli.name}")

    async def _search(
        self,
        started: float,
        inp: CacheInput,
        part: _Partition,
        query: str,
        entities: Entities,
        vec: NDArray[np.float32],
        budget_end: float,
    ) -> ServedLookup:
        matrix = np.stack(part.vectors)
        sims = matrix @ vec
        order = np.argsort(-sims)[: self.policy.top_k]
        best = float(sims[order[0]])
        above = [
            (int(i), float(sims[i])) for i in order if sims[i] >= self.policy.retrieval_threshold
        ]
        if not above:
            return self._result(started, "below_threshold", score=best, ran=True)
        first_reason = ""
        for idx, score in above:
            rec = part.records[idx]
            reason = self._untrusted_read_check(rec, inp)
            if reason is None:
                reason = mismatch(rec.entities, entities)
            if reason is None:
                try:
                    reason = await self._nli_verdict(rec, query, budget_end)
                except _ModelFailure as exc:
                    return self._result(started, exc.reason, score=score, ran=True)
            if reason is None:
                return self._accept(started, rec, score)
            first_reason = first_reason or reason
        return self._result(started, first_reason, score=above[0][1], ran=True)

    def _accept(self, started: float, rec: _Record, score: float) -> ServedLookup:
        label = "" if self._nli.kind == "nli_model" else f";guard={self._nli.kind}"
        return self._result(
            started,
            f"semantic_hit{label}",
            hit=True,
            score=score,
            provenance=f"semantic;emb={self._emb.name};nli={self._nli.name}",
            text=rec.text,
            ran=True,
            mode=rec.execution_mode,
        )

    def _untrusted_read_check(self, rec: _Record, inp: CacheInput) -> str | None:
        if self._clock() >= rec.expires:
            return "expired"
        if rec.tenant != inp.tenant_scope:
            return "scope_mismatch"
        if text_digest(rec.text) != rec.text_sha256:
            return "integrity_failed"
        if rec.schema != inp.response_format or rec.execution_mode != inp.execution_mode:
            return "stale_metadata"
        served = check_response(rec.text, inp.response_format)
        return None if served.eligible else f"revalidation_failed:{served.reason}"

    async def _nli_verdict(self, rec: _Record, query: str, budget_end: float) -> str | None:
        """Both directions, always. Returns a rejection reason, or None to accept."""
        a, b = self._frame(rec.query), self._frame(query)
        scores = await self._model(
            self._nli.score_pairs, [(a, b), (b, a)], budget_end - time.monotonic(), "nli"
        )
        entailment = min(s.entailment for s in scores)
        contradiction = max(s.contradiction for s in scores)
        if contradiction > self.policy.nli_max_contradiction:
            return "nli_contradiction"
        if entailment < self.policy.nli_min_entailment:
            return "nli_not_entailed"
        return None

    # --- store ---------------------------------------------------------------

    async def store_input(self, inp: CacheInput, text: str) -> bool:
        if not self._enabled:
            self.reasons.record("store_kill_switch")
            return False
        decision = check_request(inp)
        verdict = check_response(text, inp.response_format)
        gate = check_semantic(
            inp,
            opted_in=self.policy.opted_in_tenants,
            tasks=self.policy.tasks,
            max_query_chars=self.policy.max_query_chars,
        )
        if not decision.eligible:
            self.reasons.record(f"store_bypass:{decision.reason}")
            return False
        if not verdict.eligible:
            self.reasons.record(f"store_bypass:{verdict.reason}")
            return False
        if not gate.allowed:
            self.reasons.record(f"store_{gate.reason}")
            return False
        query = user_text(inp)
        entities = extract(query)
        if entities is None:
            self.reasons.record("store_entity_uncertain")
            return False
        try:
            vec = (await self._model(self._emb.embed, [query], self.policy.timeout_s, "embed"))[0]
        except _ModelFailure as exc:
            self.reasons.record(f"store_{exc.reason}")
            return False
        self._insert(inp, gate.task, query, entities, text, vec)
        self.reasons.record("stored")
        return True

    def _insert(
        self,
        inp: CacheInput,
        task: str,
        query: str,
        entities: Entities,
        text: str,
        vec: NDArray[np.float32],
    ) -> None:
        digest = self._digest(inp, task)
        part = self._parts.pop(digest, None) or _Partition(
            tenant=inp.tenant_scope,
            meta=self._meta(self.ctx),
            alias=inp.alias,
            resolved_model=inp.resolved_model,
        )
        self._parts[digest] = part
        for i, rec in enumerate(part.records):
            if rec.query == query:
                del part.records[i]
                del part.vectors[i]
                break
        part.records.append(
            _Record(
                query=query,
                entities=entities,
                text=text,
                text_sha256=text_digest(text),
                tenant=inp.tenant_scope,
                execution_mode=inp.execution_mode,
                schema=inp.response_format,
                expires=self._clock() + self.policy.ttl_s,
            )
        )
        part.vectors.append(vec.astype(np.float32))
        while len(part.records) > self.policy.max_per_partition:
            part.records.pop(0)
            part.vectors.pop(0)
        while len(self._parts) > self.policy.max_partitions:
            self._parts.popitem(last=False)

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
