"""POST /v1/chat/completions: the supported OpenAI subset, JSON and SSE, with the cache.

Supported (PRD J01): text `messages` (system, user, assistant), `model` alias, `temperature`,
`top_p`, `max_completion_tokens`, `stream`, `stop`, `response_format` (json_object or
json_schema). Everything else is rejected with a 400 that names the parameter: tools,
tool_choice, functions, n greater than 1, multimodal content, stream_options, logprobs, seed
and any unknown field. Nothing is silently ignored.

Typed errors (body `{"error": {"code", "message", "param"}}`, header `x-request-id` always):
400 unsupported_parameter | invalid_request, 401 unauthorized, 403 forbidden,
413 payload_too_large, 429 rate_limited | budget_exhausted, 502 provider_error |
replay_miss | validation_failed | no_valid_response, 503 provider_unavailable,
504 deadline_exceeded.

STREAMING (`stream=true`) AND WHAT IT IS NOT
    The reply is Server-Sent Events: `chat.completion.chunk` objects (index 0, a role chunk,
    content chunks, a final chunk with `finish_reason` and `usage` where the provider reported
    it) and `data: [DONE]` after a normal stream. Content is NEVER generated live here. The
    cascade runs to completion and its verified answer is buffered in full; only then is it
    emitted in chunks. Chunked emission of a verified response is NOT live token generation,
    and the response says so in the `x-cognyx-stream: buffered-verified-chunked` header. A
    small-model draft is never streamed: it is discarded or accepted before byte one of
    content. Real token-by-token streaming is only permitted on the direct strong route when
    no full-response validation is required; the frozen cascade seam exposes no such signal,
    so it is deliberately not enabled (see the report). `: keep-alive` comment lines are sent
    while waiting so proxies do not time the connection out.

    Failure after the headers are sent: one `data: {"error": {...}}` event (same body as a
    typed error) and the stream ends. No `[DONE]` follows an error, and no other model's
    content is ever spliced into an open stream. Failures before the headers (auth,
    validation, unknown model, admission) are ordinary HTTP errors.

Deadlines: one monotonic `Deadline` per request, with a per-stage cap for the cache and the
router. A cache or router that is slow or broken degrades to a miss or the direct strong
route; only the cascade can produce 504.

Cache: looked up before routing and written after a verified, complete (`stop`) answer. The
cache re-checks eligibility before lookup, write and serve (see app/cache). A client that
sends `Cache-Control: no-cache` or `no-store` bypasses it. Cache hits return `usage: null`
(no provider tokens were spent, and none are invented).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from app.analytics.metrics import AttemptEvent, RequestEvent
from app.analytics.reports import DEFAULT_PRICE_TABLE
from app.auth import SCOPE_CHAT, GatewayError, authenticate_request
from app.cache.guard import validate_output
from app.cache.keys import canonical_json
from app.cache.serving import ServedLookup
from app.cascade import CascadeOutcome
from app.cascade.engine import CascadeError
from app.policies import Reservation, conservative_token_estimate, estimate_reservation_usd
from app.providers.base import CompletionResult, Deadline, ProviderError, ProviderRequest
from app.providers.replay import ReplayMissError
from app.reliability import (
    CircuitOpenError,
    ProviderSaturatedError,
    ProviderTimeoutError,
    to_gateway_error,
)
from app.schemas import (
    AttemptRecord,
    AttemptRole,
    AttemptStatus,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    ErrorBody,
    ErrorCode,
    ErrorResponse,
    ResponseMessage,
    RouteDecision,
    Usage,
)

log = logging.getLogger("cognyx.api.chat")
router = APIRouter()

# Fields a client may plausibly send that this gateway deliberately does not support.
UNSUPPORTED_FIELDS = frozenset(
    {
        "tools",
        "tool_choice",
        "functions",
        "function_call",
        "n",
        "logprobs",
        "top_logprobs",
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
        "seed",
        "user",
        "parallel_tool_calls",
        "audio",
        "modalities",
        "stream_options",
    }
)

_HTTP_FOR_CODE: dict[ErrorCode, int] = {
    "unsupported_parameter": 400,
    "invalid_request": 400,
    "unauthorized": 401,
    "forbidden": 403,
    "payload_too_large": 413,
    "rate_limited": 429,
    "budget_exhausted": 429,
    "provider_error": 502,
    "provider_unavailable": 503,
    "deadline_exceeded": 504,
    "validation_failed": 502,
    "replay_miss": 502,
    "no_valid_response": 502,
}
_ADMISSION_CODES: frozenset[ErrorCode] = frozenset(
    {"forbidden", "rate_limited", "budget_exhausted", "payload_too_large"}
)


@dataclass(frozen=True)
class StageBudgets:
    """Per-stage caps inside the request deadline. Override with `app.state.stage_budgets`."""

    cache_s: float = 2.0
    router_s: float = 0.5
    keepalive_s: float = 10.0
    chunk_chars: int = 48


class Admission(Protocol):
    """The seam at `app.state.admission` for size caps and per-tenant quotas, implemented by
    `policies.RequestPolicy`. It runs before any cache or provider work.

    Return None to admit, or a `GatewayError`. The error carries its own typed code, the
    offending parameter and any headers, so a quota refusal can reach the client as the 429
    WITH retry-after that J06 requires rather than a bare 429.

    Budgets are not here: a reservation has a lifecycle, so it is taken and settled around
    the provider call instead (see `_reserve` and `_settle`).
    """

    async def admit(
        self, tenant_scope: str, request: ChatCompletionRequest, *, body_bytes: int
    ) -> GatewayError | None: ...


class ChatError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code, self.message, self.param = code, message, param
        # retry-after on a 429: a refusal with no retry guidance is not actionable (J06).
        self.headers = headers or {}

    def body(self) -> ErrorResponse:
        return ErrorResponse(
            error=ErrorBody(code=self.code, message=self.message, param=self.param)
        )


def error_response(
    code: ErrorCode,
    message: str,
    param: str | None = None,
    request_id: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, param=param))
    out = dict(headers or {})
    if request_id:
        out["x-request-id"] = request_id
    return JSONResponse(
        status_code=_HTTP_FOR_CODE[code], content=body.model_dump(), headers=out or None
    )


def classify_validation_error(exc: ValidationError, payload: dict[str, object]) -> JSONResponse:
    """Say which parameter is unsupported rather than returning a generic 422."""
    offending = sorted(set(payload) & UNSUPPORTED_FIELDS)
    if offending:
        return error_response(
            "unsupported_parameter",
            f"this gateway does not support {offending[0]!r}; see docs/PRD.md section 5 (J01)",
            param=offending[0],
        )
    for err in exc.errors():
        loc = err.get("loc") or ()
        if err.get("type") == "extra_forbidden" and loc:
            name = str(loc[-1])
            return error_response(
                "unsupported_parameter", f"unknown parameter {name!r}", param=name
            )
        if loc and loc[-1] == "content" and isinstance(err.get("input"), list | dict):
            return error_response(
                "unsupported_parameter",
                "multimodal message content is not supported; content must be a string",
                param=".".join(str(p) for p in loc),
            )
    first = exc.errors()[0]
    where = ".".join(str(p) for p in (first.get("loc") or ()))
    return error_response(
        "invalid_request", first.get("msg", "invalid request"), param=where or None
    )


# A client may supply x-request-id for correlation, so it is attacker-controlled input: it
# is echoed in response headers and stored as a ledger row key. Bounded to a conservative
# id charset; anything else is replaced by a generated id rather than rejected, because a
# malformed correlation header is not a reason to fail the request.
_REQUEST_ID_RE = re.compile(r"\A[A-Za-z0-9._:-]{1,128}\Z")


def request_id_for(request: Request) -> str:
    supplied = request.headers.get("x-request-id", "")
    return supplied if _REQUEST_ID_RE.match(supplied) else f"req_{uuid.uuid4().hex[:16]}"


def authorize(request: Request) -> JSONResponse | str:
    """Returns the tenant scope, or an error response.

    Delegates to `app.auth`, so the request path and the operator endpoints derive the SAME
    scope from the same key: otherwise a caller cannot read its own traces. app.auth keys off
    a digest of the whole token (a prefix would merge keys like sk-live-... into one tenant),
    derives the scope from the key record rather than from key material, and enforces the
    key's scopes. With no keys configured the gateway is loopback-only and every caller is
    the local tenant. Once keys exist, a bad key never reaches a provider (PRD J06).
    """
    got = authenticate_request(request, SCOPE_CHAT)
    return got if isinstance(got, JSONResponse) else got.tenant_scope


# --- ledger ------------------------------------------------------------------

_ROLES: frozenset[str] = frozenset(
    {"small_draft", "strong_direct", "strong_escalated", "cache_exact", "cache_semantic"}
)


def _as_role(raw: str) -> AttemptRole:
    """Never widen the ledger's role vocabulary at runtime."""
    return cast("AttemptRole", raw) if raw in _ROLES else "strong_direct"


def _row(app_state: object, request_id: str, scope: str, **kw: object) -> AttemptRecord:
    settings = app_state.settings  # type: ignore[attr-defined]
    base: dict[str, object] = {
        "attempt_id": f"att_{uuid.uuid4().hex[:12]}",
        "request_id": request_id,
        "tenant_scope": scope,
        "mode": settings.execution_mode,
        "role": "strong_direct",
        "model_id": "unknown",
        "provider": "unknown",
        "input_tokens": None,
        "output_tokens": None,
        "harness_overhead_tokens": 0,
        "usage_source": "unknown",
        "price_table_version": settings.price_table_version,
        "actual_or_estimated": "estimated",
        "cost_usd": None,
        "finished": time.time(),
    }
    return AttemptRecord.model_validate({**base, **kw})


def _record(
    app_state: object,
    request_id: str,
    scope: str,
    model_id: str,
    started: float,
    status: AttemptStatus,
    attempts: tuple[CompletionResult, ...] = (),
    accepted_from: str = "",
) -> None:
    """One ledger row per attempt. A failure, timeout or cancellation still gets a row."""
    ledger = app_state.ledger  # type: ignore[attr-defined]
    if not attempts:
        ledger.write_attempt(
            _row(app_state, request_id, scope, model_id=model_id, started=started, status=status)
        )
        return
    for index, attempt in enumerate(attempts):
        is_last = index == len(attempts) - 1
        role = accepted_from if is_last and accepted_from else "small_draft"
        ledger.write_attempt(
            _row(
                app_state, request_id, scope,
                mode=attempt.execution_mode,
                role=_as_role(role),
                model_id=attempt.model_id,
                provider=app_state.provider_name,  # type: ignore[attr-defined]
                input_tokens=attempt.input_tokens,
                output_tokens=attempt.output_tokens,
                harness_overhead_tokens=attempt.harness_overhead_tokens,
                usage_source=attempt.usage_source,
                actual_or_estimated="actual" if attempt.cost_usd is not None else "estimated",
                cost_usd=attempt.cost_usd,
                started=started,
                status="ok" if is_last and status == "ok" else "rejected",
            )
        )  # fmt: skip


def _record_cache(app_state: object, request_id: str, scope: str, got: ServedLookup) -> None:
    """Cache compute is spend. A hit, or a lookup that ran a model and missed, gets a row;
    its dollar cost is unknown (None), never a silent zero."""
    if not got.verdict.hit and not got.inference_ran:
        return
    reason = got.verdict.reason
    status: AttemptStatus = "ok"
    if not got.verdict.hit:
        status = (
            "timeout"
            if reason.endswith("_timeout")
            else "error"
            if reason.endswith("_error")
            else "rejected"
        )
    now = time.time()
    app_state.ledger.write_attempt(  # type: ignore[attr-defined]
        _row(
            app_state, request_id, scope,
            role="cache_semantic" if got.stage == "semantic" else "cache_exact",
            model_id="cache", provider="cache",
            started=now - (got.verdict.latency_ms or 0.0) / 1000.0, finished=now, status=status,
        )
    )  # fmt: skip


# --- stages ------------------------------------------------------------------


def _locale(request: Request) -> str:
    raw = request.headers.get("accept-language", "").split(",")[0].split(";")[0].strip().lower()
    return raw if re.fullmatch(r"[a-z]{2,3}(-[a-z0-9]{2,8})?", raw) else "und"


def _map_provider_error(exc: BaseException) -> ChatError:
    """Typed mapping. Messages are generic on purpose: provider stderr may hold prompt text.

    `reliability.to_gateway_error` owns the guarded provider's own refusals, so saturation is
    a 429 carrying retry-after and an open breaker is a 503. Neither ever demotes the request
    to an unverified weaker model: the client gets a typed error instead (PRD section 4).
    """
    if isinstance(exc, ProviderSaturatedError | CircuitOpenError | ProviderTimeoutError):
        mapped = to_gateway_error(exc)
        return ChatError(mapped.code, mapped.message, mapped.param, dict(mapped.headers))
    chain: list[BaseException | None] = [exc, exc.__cause__, exc.__context__]
    if isinstance(exc, ReplayMissError):
        return ChatError("replay_miss", "no recorded replay entry for this request")
    if any(isinstance(e, TimeoutError | httpx.TimeoutException) for e in chain):
        return ChatError("deadline_exceeded", "the provider timed out")
    if any(isinstance(e, httpx.ConnectError | ConnectionError) for e in chain):
        return ChatError("provider_unavailable", "the provider is unavailable")
    return ChatError("provider_error", "the provider failed")


async def _cache_lookup(
    app_state: object, parsed: ChatCompletionRequest, scope: str, locale: str, budget: float
) -> ServedLookup | None:
    """None means miss or degrade. A broken or slow cache never fails the request."""
    cache = app_state.cache  # type: ignore[attr-defined]
    try:
        if hasattr(cache, "lookup_served"):
            return await asyncio.wait_for(
                cache.lookup_served(parsed, scope, locale=locale), timeout=max(budget, 0.0)
            )
        await asyncio.wait_for(cache.lookup(parsed, scope), timeout=max(budget, 0.0))
    except Exception as exc:  # noqa: BLE001 - fail closed: any cache failure is a miss
        log.warning("cache lookup degraded: %s", type(exc).__name__)
    return None


async def _store(
    app_state: object, parsed: ChatCompletionRequest, scope: str, locale: str, text: str
) -> None:
    cache = app_state.cache  # type: ignore[attr-defined]
    try:
        if hasattr(cache, "store_served"):
            await cache.store_served(parsed, scope, text, locale=locale)
        else:
            await cache.store(parsed, scope, text)
    except Exception as exc:  # noqa: BLE001
        log.warning("cache store degraded: %s", type(exc).__name__)


async def _route(app_state: object, parsed: ChatCompletionRequest, budget: float) -> RouteDecision:
    try:
        return await asyncio.wait_for(
            app_state.router.decide(parsed, None),  # type: ignore[attr-defined]
            timeout=max(budget, 0.0),
        )
    except Exception as exc:  # noqa: BLE001 - router failure means direct strong, never a guess
        log.warning("router degraded to direct strong: %s", type(exc).__name__)
        policy = app_state.settings.policy_version  # type: ignore[attr-defined]
        return RouteDecision(
            route="strong", policy_version=policy, reason="router_failed_direct_strong"
        )


def _reserve(
    app_state: object, scope: str, parsed: ChatCompletionRequest
) -> Reservation | None:
    """A conservative budget reservation, taken before the first provider call. None when no
    cap is configured.

    Priced against the STRONG model and the full output cap even when the router picked the
    small route, because a cascade may escalate: a reservation must never be smaller than the
    real spend. Raises `GatewayError` when the cap would be exceeded.
    """
    guard = getattr(app_state, "budgets", None)
    if guard is None:
        return None
    settings = app_state.settings  # type: ignore[attr-defined]
    chars = sum(len(m.content) for m in parsed.messages)
    estimate = estimate_reservation_usd(
        DEFAULT_PRICE_TABLE,
        settings.strong_model,
        input_tokens=conservative_token_estimate(chars),
        max_output_tokens=parsed.max_completion_tokens or settings.max_output_tokens,
        harness_overhead_tokens=settings.harness_overhead_reserve_tokens,
    )
    reservation: Reservation = guard.reserve(scope, estimate)
    return reservation


def _settle(app_state: object, plan: Plan, rows: Sequence[AttemptRecord]) -> None:
    """Close the reservation against the LEDGER, which is the source of truth for what this
    request actually cost: rejected drafts, retries and failed attempts all have rows.

    No rows at all means nothing was attempted, so the reservation is released. Any attempt
    with an unknown cost makes the whole actual unknown, and policies then bills the
    reservation: an unknown cost is never silently zero (.claude/rules/cost-accounting.md).
    """
    if plan.reservation is None:
        return
    guard = app_state.budgets  # type: ignore[attr-defined]
    if not rows:
        guard.release(plan.reservation)
        return
    costs = [r.cost_usd for r in rows]
    actual = None if any(c is None for c in costs) else sum(c for c in costs if c is not None)
    guard.settle(plan.reservation, actual)


def _finish(
    app_state: object, plan: Plan, *, error: ErrorCode | None, ttft_ms: float | None = None
) -> None:
    """One call per response path: settle the budget reservation, then record the telemetry.

    Counted from the Plan onward. A request refused BEFORE a Plan exists (auth, a scope, a
    malformed body, an unknown alias, a quota, a budget cap) never reached the cache, the
    router or a provider, so it is not a routing or latency sample and is not folded into
    these quantiles. Those refusals are visible in the typed response and the access log.

    A failed request is still counted as a request, with its typed code: the PRD's quality
    denominators count a failure as a quality failure, not as a missing sample.
    """
    # One read of this request's rows, shared by the settlement and the telemetry: they
    # need the same rows, and the ledger is on the hot path of every response.
    rows = app_state.ledger.attempts_for(plan.request_id)  # type: ignore[attr-defined]
    _settle(app_state, plan, rows)
    metrics = getattr(app_state, "telemetry_metrics", None)
    if metrics is None:
        return
    mode = rows[0].mode if rows else app_state.settings.execution_mode  # type: ignore[attr-defined]
    roles = {r.role for r in rows}
    escalated = "strong_escalated" in roles
    stage_ms = dict(plan.stage_ms)
    if rows:
        stage_ms["draft" if plan.decision.route == "small" else "strong"] = sum(
            (r.finished - r.started) * 1000.0 for r in rows
        )
    metrics.record_request(
        RequestEvent(
            request_id=plan.request_id,
            mode=mode,
            route="cache" if plan.served is not None else plan.decision.route,
            # "hit-exact" and "hit-semantic" are the labels chat.py uses; the metric's closed
            # set spells them with underscores.
            cache_result=plan.cache_label.replace("-", "_"),
            outcome="error" if error else "ok",
            error_code=error,
            escalated=escalated,
            accepted_small="small_draft" in roles and not escalated and error is None,
            stage_ms=stage_ms,
            total_ms=(time.time() - plan.started) * 1000.0,
            ttft_ms=ttft_ms,
            finished_at=time.time(),
        )
    )
    for r in rows:
        metrics.record_attempt(
            AttemptEvent(
                mode=r.mode,
                role=r.role,
                status=r.status,
                duration_ms=(r.finished - r.started) * 1000.0,
                input_tokens=r.input_tokens,
                output_tokens=r.output_tokens,
                cost_usd=r.cost_usd,
                usage_source=r.usage_source,
            )
        )


def _provider_request(
    app_state: object, parsed: ChatCompletionRequest, model_id: str
) -> ProviderRequest:
    return ProviderRequest(
        model_id=model_id,
        model_revision=app_state.model_revision,  # type: ignore[attr-defined]
        messages=[m.model_dump() for m in parsed.messages],
        temperature=parsed.temperature,
        top_p=parsed.top_p,
        max_output_tokens=parsed.max_completion_tokens,
        stop=[parsed.stop] if isinstance(parsed.stop, str) else parsed.stop,
        response_format=parsed.response_format.model_dump() if parsed.response_format else None,
    )


@dataclass(frozen=True)
class Plan:
    request_id: str
    scope: str
    parsed: ChatCompletionRequest
    locale: str
    started: float
    deadline: Deadline
    served: ServedLookup | None
    decision: RouteDecision
    model_id: str
    cache_label: str
    cacheable: bool
    reservation: Reservation | None = None
    # Measured, never estimated. Built once and not mutated. Stages that were not measured
    # are absent rather than zero: a zero would read as "instant".
    stage_ms: Mapping[str, float] = field(default_factory=dict)


async def _final_checks(plan: Plan, outcome: CascadeOutcome) -> CompletionResult:
    """The API edge never blesses anything: a failed or partial result is a typed error."""
    result = outcome.result
    if result.error or result.finish_reason == "error":
        raise ChatError("no_valid_response", "no valid response was produced")
    fmt = plan.parsed.response_format
    if fmt is not None:
        problem = validate_output(result.text, canonical_json(fmt.model_dump(exclude_none=True)))
        if problem:
            raise ChatError("validation_failed", f"the response failed validation: {problem}")
    return result


async def _run_cascade(app_state: object, plan: Plan) -> tuple[CascadeOutcome, CompletionResult]:
    if plan.deadline.expired():
        raise ChatError("deadline_exceeded", "the request deadline passed before inference")
    preq = _provider_request(app_state, plan.parsed, plan.model_id)
    try:
        outcome = await asyncio.wait_for(
            app_state.cascade.run(plan.parsed, preq, plan.decision, plan.deadline),  # type: ignore[attr-defined]
            timeout=plan.deadline.remaining(),
        )
    except TimeoutError as exc:
        _record(app_state, plan.request_id, plan.scope, plan.model_id, plan.started, "timeout")
        raise ChatError("deadline_exceeded", "the request deadline was exceeded") from exc
    except CascadeError as exc:
        # The cascade's own failure is already typed, and it carries every attempt precisely
        # so discarded spend is not lost. Letting it escape produced an untyped 500 AND an
        # empty ledger for a request that had already paid for a draft.
        status = "timeout" if exc.code == "deadline_exceeded" else "error"
        _record(
            app_state, plan.request_id, plan.scope, plan.model_id, plan.started,
            cast("AttemptStatus", status), tuple(getattr(exc, "attempts", ())),
        )  # fmt: skip
        raise ChatError(exc.code, exc.message) from exc
    except ProviderError as exc:
        err = _map_provider_error(exc)
        status_p: AttemptStatus = "timeout" if err.code == "deadline_exceeded" else "error"
        _record(app_state, plan.request_id, plan.scope, plan.model_id, plan.started, status_p)
        raise err from exc
    try:
        result = await _final_checks(plan, outcome)
    except ChatError:
        _record(app_state, plan.request_id, plan.scope, plan.model_id, plan.started, "error",
                outcome.attempts)  # fmt: skip
        raise
    _record(app_state, plan.request_id, plan.scope, plan.model_id, plan.started, "ok",
            outcome.attempts, outcome.accepted_from)  # fmt: skip
    if plan.cacheable and result.finish_reason == "stop":
        await _store(app_state, plan.parsed, plan.scope, plan.locale, result.text)
    return outcome, result


def _usage(result: CompletionResult | None) -> Usage | None:
    if result is None or result.input_tokens is None or result.output_tokens is None:
        return None
    return Usage(
        prompt_tokens=result.input_tokens,
        completion_tokens=result.output_tokens,
        total_tokens=result.input_tokens + result.output_tokens,
    )


def _headers(plan: Plan, mode: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    route = plan.cache_label if plan.served and plan.served.verdict.hit else plan.decision.route
    return {
        "x-request-id": plan.request_id,
        "x-cognyx-route": route,
        "x-cognyx-mode": mode,
        "x-cognyx-cache": plan.cache_label,
        **(extra or {}),
    }


def _json_body(plan: Plan, text: str, finish: str, usage: Usage | None) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id=f"chatcmpl_{plan.request_id}",
        created=int(plan.started),
        model=plan.parsed.model,
        choices=[
            Choice(
                index=0,
                message=ResponseMessage(role="assistant", content=text),
                finish_reason=finish,  # type: ignore[arg-type]
            )
        ],
        usage=usage,
    )


# --- SSE ---------------------------------------------------------------------


def split_chunks(text: str, size: int) -> list[str]:
    """Lossless split on whitespace boundaries: ''.join(split_chunks(t, n)) == t."""
    chunks: list[str] = []
    current = ""
    for piece in re.findall(r"\s+|\S+", text):
        if current and len(current) + len(piece) > size:
            chunks.append(current)
            current = ""
        current += piece
    if current:
        chunks.append(current)
    return chunks


def _event(chunk: ChatCompletionChunk) -> bytes:
    data = chunk.model_dump()
    if data["usage"] is None:
        del data["usage"]
    for choice in data["choices"]:
        choice["delta"] = {k: v for k, v in choice["delta"].items() if v is not None}
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _chunk(
    plan: Plan, delta: ChoiceDelta, finish: str | None = None, usage: Usage | None = None
) -> bytes:
    return _event(
        ChatCompletionChunk(
            id=f"chatcmpl_{plan.request_id}",
            created=int(plan.started),
            model=plan.parsed.model,
            choices=[ChunkChoice(index=0, delta=delta, finish_reason=finish)],  # type: ignore[arg-type]
            usage=usage,
        )
    )


def _error_event(err: ChatError) -> bytes:
    return f"data: {json.dumps(err.body().model_dump(), ensure_ascii=False)}\n\n".encode()


async def _stream(app_state: object, plan: Plan, budgets: StageBudgets) -> AsyncIterator[bytes]:
    """Buffer the whole verified answer first, THEN emit it. See the module docstring."""
    task: asyncio.Task[tuple[CascadeOutcome, CompletionResult]] | None = None
    failed: ErrorCode | None = None
    first_byte: float | None = None
    try:  # the finally settles the reservation and records however this stream ends
        if plan.served is not None and plan.served.verdict.hit:
            text, finish, usage = plan.served.text or "", "stop", None
        else:
            task = asyncio.ensure_future(_run_cascade(app_state, plan))
            while not task.done():
                await asyncio.wait({task}, timeout=budgets.keepalive_s)
                if not task.done():
                    yield b": keep-alive\n\n"
            _, result = task.result()
            text, finish, usage = result.text, result.finish_reason, _usage(result)
        first_byte = time.time()
        yield _chunk(plan, ChoiceDelta(role="assistant"))
        for piece in split_chunks(text, budgets.chunk_chars):
            yield _chunk(plan, ChoiceDelta(content=piece))
        yield _chunk(plan, ChoiceDelta(), finish=finish, usage=usage)
        yield b"data: [DONE]\n\n"
    except ChatError as err:
        failed = err.code
        yield _error_event(err)  # documented stream error; no [DONE] follows
    except (asyncio.CancelledError, GeneratorExit):
        failed = "no_valid_response"
        if task is not None and not task.done():
            task.cancel()
        _record(app_state, plan.request_id, plan.scope, plan.model_id, plan.started, "cancelled")
        raise
    except Exception:  # noqa: BLE001
        failed = "provider_error"
        log.exception("stream failed after headers")
        yield _error_event(ChatError("provider_error", "the stream failed"))
    finally:
        # TTFT is the time to the FIRST CONTENT BYTE of a verified answer, not to the first
        # keep-alive comment: the cascade has already completed by then (see the docstring).
        ttft = (first_byte - plan.started) * 1000.0 if first_byte is not None else None
        _finish(app_state, plan, error=failed, ttft_ms=ttft)


# --- the endpoint --------------------------------------------------------------


@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    app_state = request.app.state
    settings = app_state.settings
    request_id = request_id_for(request)
    deadline = Deadline.after(settings.request_deadline_s)
    started = time.time()

    def fail(
        code: ErrorCode,
        message: str,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> JSONResponse:
        return error_response(code, message, param, request_id, headers)

    scope = authorize(request)
    if isinstance(scope, JSONResponse):
        scope.headers["x-request-id"] = request_id
        return scope

    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > settings.max_body_bytes:
        return fail("payload_too_large", f"body exceeds {settings.max_body_bytes} bytes")
    raw = await request.body()
    if len(raw) > settings.max_body_bytes:
        return fail("payload_too_large", f"body exceeds {settings.max_body_bytes} bytes")
    try:
        payload = json.loads(raw)
    except ValueError:
        return fail("invalid_request", "body is not valid JSON")
    if not isinstance(payload, dict):
        return fail("invalid_request", "body must be a JSON object")
    try:
        parsed = ChatCompletionRequest.model_validate(payload)
    except ValidationError as exc:
        err = classify_validation_error(exc, payload)
        err.headers["x-request-id"] = request_id
        return err
    if parsed.model not in settings.model_aliases:
        return fail("invalid_request", f"unknown model alias {parsed.model!r}", "model")

    admission = getattr(app_state, "admission", None)
    if admission is not None:
        refusal = await admission.admit(scope, parsed, body_bytes=len(raw))
        if refusal is not None:
            denied: JSONResponse = refusal.to_response()
            denied.headers["x-request-id"] = request_id
            return denied

    budgets: StageBudgets = getattr(app_state, "stage_budgets", StageBudgets())
    locale = _locale(request)
    no_cache = any(
        t in request.headers.get("cache-control", "").lower() for t in ("no-cache", "no-store")
    )
    served: ServedLookup | None = None
    stage_ms: dict[str, float] = {}
    if not no_cache:
        budget = min(budgets.cache_s, deadline.remaining())
        t0 = time.perf_counter()
        served = await _cache_lookup(app_state, parsed, scope, locale, budget)
        stage_ms["cache"] = (time.perf_counter() - t0) * 1000.0
        if served is not None:
            _record_cache(app_state, request_id, scope, served)
    hit = served is not None and served.verdict.hit and served.text is not None
    t0 = time.perf_counter()
    decision = await _route(app_state, parsed, min(budgets.router_s, deadline.remaining()))
    stage_ms["router"] = (time.perf_counter() - t0) * 1000.0
    model_id = settings.small_model if decision.route == "small" else settings.strong_model
    label = "bypass" if no_cache else "miss"
    if hit and served is not None:
        label = f"hit-{served.verdict.kind}"
    elif served is not None and served.verdict.reason.startswith("bypass"):
        label = "bypass"
    # A cache hit spends nothing with a provider, so it takes no reservation: a tenant at
    # its cap is still served from its own cache rather than refused for a free answer.
    reservation: Reservation | None = None
    if not hit:
        try:
            reservation = _reserve(app_state, scope, parsed)
        except GatewayError as exc:
            denied = exc.to_response()
            denied.headers["x-request-id"] = request_id
            return denied
    plan = Plan(request_id, scope, parsed, locale, started, deadline,
                served if hit else None, decision, model_id, label, not no_cache,
                reservation, stage_ms)  # fmt: skip
    mode = served.entry_mode if hit and served and served.entry_mode else settings.execution_mode

    if parsed.stream:
        return StreamingResponse(
            _stream(app_state, plan, budgets),
            media_type="text/event-stream",
            headers=_headers(
                plan,
                mode,
                {
                    "cache-control": "no-cache",
                    "x-accel-buffering": "no",
                    "x-cognyx-stream": "buffered-verified-chunked",
                },  # fmt: skip
            ),
        )
    if hit and served is not None:
        _finish(app_state, plan, error=None)
        body = _json_body(plan, served.text or "", "stop", None)
        return JSONResponse(content=body.model_dump(), headers=_headers(plan, mode))
    failed: ErrorCode | None = None
    try:
        _, result = await _run_cascade(app_state, plan)
    except ChatError as err:
        failed = err.code
        return fail(err.code, err.message, err.param, err.headers)
    finally:
        _finish(app_state, plan, error=failed)
    body = _json_body(plan, result.text, result.finish_reason, _usage(result))
    return JSONResponse(content=body.model_dump(), headers=_headers(plan, result.execution_mode))
