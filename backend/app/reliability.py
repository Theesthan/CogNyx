"""Reliability controls (PRD J06): circuit breaker, bounded admission, retries, deadlines,
cancellation, and the fail-safe wrappers for cache, router and judge.

Two rules here are not negotiable and are enforced by construction and by tests:

1. A provider outage NEVER demotes a request to an unverified weaker model.
   `GuardedProvider` wraps exactly ONE provider. It has no fallback parameter, so an open
   breaker or an exhausted retry budget can only produce a typed error.
2. A cache failure is a safe miss. A router failure is a direct-strong decision. A judge
   failure returns the caller's explicit escalation value. Cancellation is never swallowed.

Nothing here knows about prompts or tenants, so nothing here can leak either.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal

from app.auth import GatewayError
from app.cache import CacheBackend
from app.providers.base import (
    CompletionResult,
    Deadline,
    HealthStatus,
    ProviderAdapter,
    ProviderError,
    ProviderRequest,
    StreamEvent,
)
from app.providers.replay import ReplayMissError
from app.router import Router
from app.schemas import CacheVerdict, ChatCompletionRequest, RouteDecision

# --- typed errors ------------------------------------------------------------


class ProviderTimeoutError(ProviderError):
    """The deadline passed, in the queue or at the provider."""


class CircuitOpenError(ProviderError):
    """The breaker is open: failed fast, no upstream call, no upstream spend."""


class ProviderSaturatedError(ProviderError):
    """The bounded queue is full: load was shed."""

    def __init__(self, message: str, retry_after_s: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class ProviderRateLimitedError(ProviderError):
    """The provider answered 429. Backpressure, not an outage: it never trips the breaker."""

    def __init__(self, message: str, retry_after_s: float = 0.0) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class ClientDisconnectedError(Exception):
    """The client went away; upstream work was cancelled."""


def to_gateway_error(exc: ProviderError) -> GatewayError:
    """Client-safe mapping. The exception text is never forwarded: it can name an endpoint."""
    if isinstance(exc, ProviderSaturatedError):
        wait = max(1, math.ceil(exc.retry_after_s))
        return GatewayError(
            "rate_limited",
            f"the gateway is saturated; retry in {wait}s",
            headers={"retry-after": str(wait)},
        )
    if isinstance(exc, CircuitOpenError):
        return GatewayError("provider_unavailable", "the provider is unavailable")
    if isinstance(exc, ProviderTimeoutError):
        return GatewayError("deadline_exceeded", "the request deadline was exceeded")
    if isinstance(exc, ReplayMissError):
        return GatewayError("replay_miss", "no recorded replay entry for this request")
    return GatewayError("provider_error", "the provider failed")


# --- circuit breaker ---------------------------------------------------------

BreakerState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """Closed, open, half-open. Single-threaded asyncio use: no locks, no awaits inside."""

    def __init__(
        self,
        *,
        failure_threshold: int,
        recovery_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = failure_threshold
        self._recovery_s = recovery_s
        self._clock = clock
        self._state: BreakerState = "closed"
        self._opened_at = 0.0
        self._probe_in_flight = False
        self.failures = 0
        self.last_success: float | None = None

    @property
    def state(self) -> BreakerState:
        if self._state == "open" and self._clock() - self._opened_at >= self._recovery_s:
            self._state = "half_open"
            self._probe_in_flight = False
        return self._state

    def before_call(self) -> None:
        state = self.state
        if state == "open":
            msg = "circuit open"
            raise CircuitOpenError(msg)
        if state == "half_open":
            if self._probe_in_flight:
                msg = "circuit half-open, probe in flight"
                raise CircuitOpenError(msg)
            self._probe_in_flight = True

    def record_success(self) -> None:
        self._state = "closed"
        self.failures = 0
        self._probe_in_flight = False
        self.last_success = self._clock()

    def record_failure(self) -> None:
        self.failures += 1
        self._probe_in_flight = False
        if self._state == "half_open" or self.failures >= self._threshold:
            self._state = "open"
            self._opened_at = self._clock()

    def record_neutral(self) -> None:
        """A client cancel, a 429 or a non-provider error: no verdict on provider health."""
        self._probe_in_flight = False


# --- bounded admission -------------------------------------------------------


class AdmissionController:
    """A concurrency semaphore plus a BOUNDED wait queue. Beyond the bound, load is shed
    immediately with retry guidance rather than queued without limit."""

    def __init__(self, *, max_concurrency: int, max_queue: int) -> None:
        self._sem = asyncio.Semaphore(max_concurrency)
        self._max_concurrency = max_concurrency
        self._max_queue = max_queue
        self.in_flight = 0
        self.queue_depth = 0
        self.peak_queue_depth = 0
        self.shed_total = 0

    @asynccontextmanager
    async def slot(self, deadline: Deadline) -> AsyncIterator[None]:
        if self.in_flight >= self._max_concurrency and self.queue_depth >= self._max_queue:
            self.shed_total += 1
            msg = "admission queue full"
            raise ProviderSaturatedError(msg, retry_after_s=1.0)
        self.queue_depth += 1
        self.peak_queue_depth = max(self.peak_queue_depth, self.queue_depth)
        try:
            async with asyncio.timeout(deadline.remaining()):
                await self._sem.acquire()
        except TimeoutError:
            msg = "deadline passed while queued"
            raise ProviderTimeoutError(msg) from None
        finally:
            self.queue_depth -= 1
        self.in_flight += 1
        try:
            yield
        finally:
            self.in_flight -= 1
            self._sem.release()


# --- retries -----------------------------------------------------------------


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff with jitter. Applies to generate() only, so a retry can
    never happen after any response bytes were emitted."""

    max_attempts: int = 2
    base_s: float = 0.2
    max_s: float = 2.0
    sleep: Callable[[float], Awaitable[None]] = field(default=asyncio.sleep)
    jitter: Callable[[], float] = field(default=random.random)  # noqa: S311

    def backoff(self, attempt: int, retry_after_s: float) -> float:
        raw = min(self.max_s, self.base_s * (1 << (attempt - 1)))
        return max(retry_after_s, raw * (0.5 + 0.5 * self.jitter()))


# --- the guarded provider ----------------------------------------------------

HealthLabel = Literal["healthy", "degraded", "unavailable", "stale"]


class GuardedProvider:
    """One provider behind a breaker, a bounded queue and a deadline.

    Deliberately takes no fallback provider: when this provider is down the answer is a
    typed error, never a weaker model's output.
    """

    def __init__(
        self,
        inner: ProviderAdapter,
        *,
        breaker: CircuitBreaker,
        admission: AdmissionController,
        retry: RetryPolicy,
        stale_after_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self.breaker = breaker
        self.admission = admission
        self._retry = retry
        self._stale_after_s = stale_after_s
        self._clock = clock
        self.name = inner.name
        self.retries_total = 0
        self.duplicate_cost_risk_total = 0

    # -- classification -------------------------------------------------------

    def _fail(self, exc: BaseException) -> ProviderError:
        """Count a provider fault and return the typed error to raise."""
        if isinstance(exc, ProviderRateLimitedError | ReplayMissError):
            self.breaker.record_neutral()  # alive but busy, or a fixture gap: not an outage
            return exc
        self.breaker.record_failure()
        if isinstance(exc, ProviderError):
            return exc
        # An unexpected worker error. Only its type name leaves: the text may name an
        # endpoint or carry a key.
        return ProviderError(f"provider worker failed: {type(exc).__name__}")

    # -- generate -------------------------------------------------------------

    async def _attempt(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        async with self.admission.slot(deadline):
            self.breaker.before_call()
            try:
                async with asyncio.timeout(deadline.remaining()):
                    result = await self._inner.generate(request, deadline)
            except asyncio.CancelledError:
                self.breaker.record_neutral()
                raise
            except TimeoutError:
                self.breaker.record_failure()
                msg = "provider did not answer before the deadline"
                raise ProviderTimeoutError(msg) from None
            except Exception as exc:
                raise self._fail(exc) from None
            self.breaker.record_success()
            return result

    def _retryable(self, exc: ProviderError) -> bool:
        return not isinstance(
            exc,
            ProviderTimeoutError | CircuitOpenError | ProviderSaturatedError | ReplayMissError,
        )

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        if deadline.expired():
            msg = "deadline expired before the provider was called"
            raise ProviderTimeoutError(msg)
        if self.breaker.state == "open":
            msg = "circuit open"
            raise CircuitOpenError(msg)
        for attempt in range(1, self._retry.max_attempts + 1):
            try:
                return await self._attempt(request, deadline)
            except ProviderError as exc:
                last = attempt >= self._retry.max_attempts
                if last or not self._retryable(exc):
                    raise
                retry_after = (
                    exc.retry_after_s if isinstance(exc, ProviderRateLimitedError) else 0.0
                )
                wait = self._retry.backoff(attempt, retry_after)
                if wait >= deadline.remaining():
                    raise
                self.retries_total += 1
                if not isinstance(exc, ProviderRateLimitedError):
                    # The failed call may still have been billed: a retry can double-pay.
                    self.duplicate_cost_risk_total += 1
                await self._retry.sleep(wait)
        msg = "retry loop exited without a result"  # unreachable: max_attempts >= 1
        raise ProviderError(msg)

    # -- stream ---------------------------------------------------------------

    async def stream(
        self, request: ProviderRequest, deadline: Deadline
    ) -> AsyncIterator[StreamEvent]:
        """Streams are never retried: bytes may already be with the client. Callers should
        iterate under `contextlib.aclosing` so a cancelled consumer closes this promptly."""
        if deadline.expired():
            msg = "deadline expired before the provider was called"
            raise ProviderTimeoutError(msg)
        async with self.admission.slot(deadline):
            self.breaker.before_call()
            upstream = self._inner.stream(request, deadline).__aiter__()
            try:
                while True:
                    try:
                        async with asyncio.timeout(deadline.remaining()):
                            event = await upstream.__anext__()
                    except StopAsyncIteration:
                        break
                    yield event
                self.breaker.record_success()
            except (asyncio.CancelledError, GeneratorExit):
                self.breaker.record_neutral()
                raise
            except TimeoutError:
                self.breaker.record_failure()
                msg = "provider stream stalled past the deadline"
                raise ProviderTimeoutError(msg) from None
            except Exception as exc:
                raise self._fail(exc) from None
            finally:
                closer = getattr(upstream, "aclose", None)
                if closer is not None:
                    with contextlib.suppress(Exception):
                        await closer()

    # -- health ---------------------------------------------------------------

    async def health_state(self) -> HealthLabel:
        state = self.breaker.state
        if state == "open":
            return "unavailable"
        if state == "half_open":
            return "degraded"
        last = self.breaker.last_success
        if last is None or self._clock() - last > self._stale_after_s:
            return "stale"
        return "healthy"

    async def health(self) -> HealthStatus:
        label = await self.health_state()
        inner = await self._inner.health()
        return HealthStatus(
            ok=label == "healthy" and inner.ok,
            detail=f"{label}; {inner.detail}",
            execution_mode=inner.execution_mode,
        )

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        return self._inner.estimate_cost(input_tokens, output_tokens)

    def stats(self) -> dict[str, int | str]:
        return {
            "retries_total": self.retries_total,
            "duplicate_cost_risk_total": self.duplicate_cost_risk_total,
            "shed_total": self.admission.shed_total,
            "peak_queue_depth": self.admission.peak_queue_depth,
            "queue_depth": self.admission.queue_depth,
            "in_flight": self.admission.in_flight,
            "breaker_state": self.breaker.state,
            "breaker_failures": self.breaker.failures,
        }


# --- client disconnect -------------------------------------------------------


async def race_disconnect[T](
    work: Awaitable[T], is_disconnected: Callable[[], Awaitable[bool]], *, poll_s: float = 0.25
) -> T:
    """Run `work` and cancel it (and so the upstream call) if the client disconnects."""
    task = asyncio.ensure_future(work)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=poll_s)
            if done:
                return task.result()
            if await is_disconnected():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                raise ClientDisconnectedError
    except asyncio.CancelledError:
        task.cancel()
        raise


# --- fail-safe wrappers ------------------------------------------------------


async def guarded_call[T](
    factory: Callable[[], Awaitable[T]], *, timeout_s: float, fallback: T
) -> T:
    """Any failure or timeout yields the caller's explicit fallback. Cancellation is a
    BaseException and is never swallowed."""
    try:
        async with asyncio.timeout(timeout_s):
            return await factory()
    except Exception:
        return fallback


async def fail_safe_cache_lookup(
    cache: CacheBackend,
    request: ChatCompletionRequest | None,
    tenant_scope: str,
    *,
    timeout_s: float,
) -> CacheVerdict:
    """A cache or index failure is a safe MISS, with the reason stated."""
    return await guarded_call(
        lambda: cache.lookup(request, tenant_scope),
        timeout_s=timeout_s,
        fallback=CacheVerdict(hit=False, reason="cache_error_safe_miss"),
    )


async def fail_safe_cache_store(
    cache: CacheBackend,
    request: ChatCompletionRequest,
    tenant_scope: str,
    response_text: str,
    *,
    timeout_s: float = 1.0,
) -> bool:
    return await guarded_call(
        lambda: cache.store(request, tenant_scope, response_text),
        timeout_s=timeout_s,
        fallback=False,
    )


async def fail_safe_route(
    router: Router,
    request: ChatCompletionRequest | None,
    features: dict[str, float] | None,
    *,
    timeout_s: float,
    policy_version: str,
) -> RouteDecision:
    """A router failure or timeout goes DIRECT STRONG. It can never choose small."""
    return await guarded_call(
        lambda: router.decide(request, features),
        timeout_s=timeout_s,
        fallback=RouteDecision(
            route="strong",
            p_small_success=None,
            threshold=None,
            policy_version=policy_version,
            reason="router_failed_direct_strong",
        ),
    )
