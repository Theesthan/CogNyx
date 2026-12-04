"""Fault tests (PRD J06, gate G8). Written before reliability.py.

Covers: timeout, 429, 5xx, malformed provider JSON, worker and index failure, a cancelled
stream, provider outage, the circuit breaker and a saturated bounded queue. It also proves
the two non-negotiable rules:

1. A provider outage NEVER demotes a request to an unverified weaker model.
2. A cache failure is a safe miss; a router or judge failure means direct strong or an
   explicit typed error.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.cache import NoOpCache
from app.cascade import StrongOnlyCascade
from app.config import Settings
from app.main import create_app
from app.providers.base import (
    CompletionResult,
    Deadline,
    HealthStatus,
    ProviderError,
    ProviderRequest,
    StreamEvent,
)
from app.providers.claude_cli import ClaudeCliAdapter
from app.reliability import (
    AdmissionController,
    CircuitBreaker,
    CircuitOpenError,
    ClientDisconnectedError,
    GuardedProvider,
    ProviderRateLimitedError,
    ProviderSaturatedError,
    ProviderTimeoutError,
    RetryPolicy,
    fail_safe_cache_lookup,
    fail_safe_cache_store,
    fail_safe_route,
    guarded_call,
    race_disconnect,
    to_gateway_error,
)
from app.schemas import CacheVerdict, ChatCompletionRequest, RouteDecision

REQ = ProviderRequest(
    model_id="claude-sonnet-5-5",
    model_revision="cli-unversioned",
    messages=[{"role": "user", "content": "2+2?"}],
    temperature=0.0,
    top_p=1.0,
    max_output_tokens=None,
    stop=None,
    response_format=None,
)

NO_RETRY = RetryPolicy(max_attempts=1)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def ok_result(text: str = "4") -> CompletionResult:
    return CompletionResult(
        model_id="claude-sonnet-5-5",
        model_revision="cli-unversioned",
        text=text,
        finish_reason="stop",
        input_tokens=7,
        output_tokens=1,
        harness_overhead_tokens=0,
        cost_usd=None,
        usage_source="fixture",
        execution_mode="replay",
    )


class FakeProvider:
    """Scripted provider. `script` items: an exception to raise, a float to sleep, or None."""

    name = "fake"

    def __init__(self, script: list[object] | None = None, *, forever: object = None) -> None:
        self.script = list(script or [])
        self.forever = forever
        self.calls = 0
        self.cancelled = 0
        self.deadlines: list[Deadline] = []
        self.stream_closed = False

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        self.calls += 1
        self.deadlines.append(deadline)
        step = self.script.pop(0) if self.script else self.forever
        try:
            if isinstance(step, BaseException):
                raise step
            if isinstance(step, float):
                await asyncio.sleep(step)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return ok_result()

    async def stream(
        self, request: ProviderRequest, deadline: Deadline
    ) -> AsyncIterator[StreamEvent]:
        try:
            for i in range(100):
                yield StreamEvent(delta=f"tok{i} ")
                await asyncio.sleep(0.01)
            yield StreamEvent(finish_reason="stop")
        finally:
            self.stream_closed = True

    async def health(self) -> HealthStatus:
        return HealthStatus(ok=True, detail="fake", execution_mode="replay")

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        return None


def guarded(
    inner: FakeProvider,
    *,
    clock: Clock | None = None,
    threshold: int = 3,
    max_concurrency: int = 4,
    max_queue: int = 4,
    retry: RetryPolicy = NO_RETRY,
) -> GuardedProvider:
    clk = clock or Clock()
    return GuardedProvider(
        inner,
        breaker=CircuitBreaker(failure_threshold=threshold, recovery_s=30.0, clock=clk),
        admission=AdmissionController(max_concurrency=max_concurrency, max_queue=max_queue),
        retry=retry,
    )


# --- timeout and deadline propagation ----------------------------------------


async def test_provider_timeout_is_typed_cancels_upstream_and_frees_the_slot() -> None:
    inner = FakeProvider(forever=5.0)
    g = guarded(inner)
    with pytest.raises(ProviderTimeoutError):
        await g.generate(REQ, Deadline.after(0.05))
    assert inner.cancelled == 1  # upstream work was cancelled, not abandoned
    assert g.admission.in_flight == 0


async def test_expired_deadline_never_reaches_the_provider() -> None:
    inner = FakeProvider()
    g = guarded(inner)
    with pytest.raises(ProviderTimeoutError):
        await g.generate(REQ, Deadline.after(0.0))
    assert inner.calls == 0


async def test_the_same_deadline_is_propagated_to_the_provider() -> None:
    inner = FakeProvider()
    g = guarded(inner)
    d = Deadline.after(5.0)
    await g.generate(REQ, d)
    assert inner.deadlines == [d]


# --- 429, 5xx, malformed, worker failure --------------------------------------


async def test_provider_429_is_retried_once_within_bounds_then_succeeds() -> None:
    inner = FakeProvider([ProviderRateLimitedError("HTTP 429", retry_after_s=0.01)])
    slept: list[float] = []

    async def fake_sleep(s: float) -> None:
        slept.append(s)

    g = guarded(inner, retry=RetryPolicy(max_attempts=2, base_s=0.01, sleep=fake_sleep))
    result = await g.generate(REQ, Deadline.after(5.0))
    assert result.text == "4"
    assert inner.calls == 2
    assert len(slept) == 1 and slept[0] >= 0.01  # honored the provider's retry-after
    assert g.stats()["retries_total"] == 1


async def test_429_does_not_trip_the_breaker_it_is_backpressure_not_an_outage() -> None:
    inner = FakeProvider(forever=ProviderRateLimitedError("HTTP 429", retry_after_s=0.0))
    g = guarded(inner, threshold=2)
    for _ in range(5):
        with pytest.raises(ProviderRateLimitedError):
            await g.generate(REQ, Deadline.after(5.0))
    assert g.breaker.state == "closed"


async def test_5xx_retries_are_bounded_and_open_the_breaker() -> None:
    inner = FakeProvider(forever=ProviderError("HTTP 503 upstream"))

    async def no_sleep(s: float) -> None:
        return None

    g = guarded(inner, threshold=3, retry=RetryPolicy(max_attempts=2, sleep=no_sleep))
    with pytest.raises(ProviderError):
        await g.generate(REQ, Deadline.after(5.0))
    assert inner.calls == 2  # bounded: never an unbounded retry loop
    with pytest.raises(ProviderError):
        await g.generate(REQ, Deadline.after(5.0))
    assert g.breaker.state == "open"


async def test_malformed_provider_json_is_a_typed_error_and_invents_no_text() -> None:
    async def runner(argv: list[str], cwd: str, env: dict[str, str]) -> tuple[int, str, str]:
        return 0, "{not json at all", ""

    g = GuardedProvider(
        ClaudeCliAdapter(runner=runner),
        breaker=CircuitBreaker(failure_threshold=3, recovery_s=30.0, clock=Clock()),
        admission=AdmissionController(max_concurrency=2, max_queue=2),
        retry=NO_RETRY,
    )
    with pytest.raises(ProviderError, match="unparseable"):
        await g.generate(REQ, Deadline.after(5.0))
    assert g.breaker.failures == 1


async def test_worker_failure_is_wrapped_and_leaks_no_endpoint_or_key() -> None:
    boom = RuntimeError("connect to http://internal-host:9/v1 failed key=sk-live-abcdef123456")
    g = guarded(FakeProvider([boom]))
    with pytest.raises(ProviderError) as e:
        await g.generate(REQ, Deadline.after(5.0))
    text = str(e.value)
    assert "internal-host" not in text and "sk-live" not in text
    assert "RuntimeError" in text


# --- circuit breaker and provider outage -------------------------------------


async def test_breaker_opens_then_fails_fast_without_calling_the_provider() -> None:
    inner = FakeProvider(forever=ProviderError("HTTP 500"))
    g = guarded(inner, threshold=3)
    for _ in range(3):
        with pytest.raises(ProviderError):
            await g.generate(REQ, Deadline.after(5.0))
    assert g.breaker.state == "open"
    before = inner.calls
    with pytest.raises(CircuitOpenError):
        await g.generate(REQ, Deadline.after(5.0))
    assert inner.calls == before  # failed fast, no upstream spend


async def test_breaker_half_open_probe_recovers_or_reopens() -> None:
    clock = Clock()
    inner = FakeProvider([ProviderError("x")] * 3 + [None])
    g = guarded(inner, clock=clock, threshold=3)
    for _ in range(3):
        with pytest.raises(ProviderError):
            await g.generate(REQ, Deadline.after(5.0))
    assert g.breaker.state == "open"
    clock.t += 31
    assert g.breaker.state == "half_open"
    result = await g.generate(REQ, Deadline.after(5.0))  # the probe succeeds
    assert result.text == "4"
    assert g.breaker.state == "closed"


async def test_failed_half_open_probe_reopens() -> None:
    clock = Clock()
    inner = FakeProvider(forever=ProviderError("still down"))
    g = guarded(inner, clock=clock, threshold=1)
    with pytest.raises(ProviderError):
        await g.generate(REQ, Deadline.after(5.0))
    clock.t += 31
    with pytest.raises(ProviderError):
        await g.generate(REQ, Deadline.after(5.0))
    assert g.breaker.state == "open"


async def test_health_reports_unavailable_degraded_and_stale() -> None:
    clock = Clock()
    g = guarded(FakeProvider(forever=ProviderError("x")), clock=clock, threshold=1)
    assert (await g.health_state()) == "stale"  # nothing has ever succeeded
    with pytest.raises(ProviderError):
        await g.generate(REQ, Deadline.after(5.0))
    assert (await g.health_state()) == "unavailable"
    clock.t += 31
    assert (await g.health_state()) == "degraded"


# --- NON-NEGOTIABLE RULE 1: an outage never demotes to a weaker model ---------


def test_guarded_provider_has_no_fallback_path_by_construction() -> None:
    import inspect

    params = set(inspect.signature(GuardedProvider.__init__).parameters)
    assert not {"fallback", "fallback_provider", "weaker", "small"} & params


def test_strong_outage_returns_a_typed_error_and_never_calls_the_small_model() -> None:
    settings = Settings()
    app = create_app(settings)
    strong = FakeProvider(forever=ProviderError("HTTP 503"))
    small_spy = FakeProvider()
    app.state.small_provider = small_spy
    app.state.cascade = StrongOnlyCascade(strong=guarded(strong, threshold=1))  # type: ignore[arg-type]
    client = TestClient(app)
    body = {"model": "cognyx-auto", "messages": [{"role": "user", "content": "2+2?"}]}

    first = client.post("/v1/chat/completions", json=body)
    second = client.post("/v1/chat/completions", json=body)  # breaker is open now

    for r in (first, second):
        assert r.status_code >= 500
        doc = r.json()
        assert "choices" not in doc  # no answer of any kind
        assert doc["error"]["code"] in {"provider_error", "provider_unavailable"}
    assert small_spy.calls == 0
    # the failed requests still have a ledger row: an error still cost time
    rows = app.state.ledger.all_attempts()
    assert rows and all(r.status == "error" for r in rows)


# --- NON-NEGOTIABLE RULE 2: cache failure is a safe miss; router failure is strong --


class BrokenCache:
    async def lookup(
        self, request: ChatCompletionRequest | None, tenant_scope: str
    ) -> CacheVerdict:
        raise RuntimeError("vector index corrupted")

    async def store(self, request: ChatCompletionRequest, tenant_scope: str, text: str) -> bool:
        raise RuntimeError("index write failed")


class HangingCache(NoOpCache):
    async def lookup(
        self, request: ChatCompletionRequest | None, tenant_scope: str
    ) -> CacheVerdict:
        await asyncio.sleep(10)
        return CacheVerdict(hit=True, kind="exact", reason="never")


class BrokenRouter:
    async def decide(
        self, request: ChatCompletionRequest | None, features: dict[str, float] | None
    ) -> RouteDecision:
        raise RuntimeError("model file missing")


class SmallRouter:
    async def decide(
        self, request: ChatCompletionRequest | None, features: dict[str, float] | None
    ) -> RouteDecision:
        return RouteDecision(route="small", policy_version="t", reason="test")


async def test_index_failure_is_a_safe_miss_with_the_reason_stated() -> None:
    v = await fail_safe_cache_lookup(BrokenCache(), None, "tenant:a", timeout_s=1.0)
    assert v.hit is False
    assert v.reason == "cache_error_safe_miss"


async def test_a_hung_cache_is_a_safe_miss_not_a_stall() -> None:
    v = await fail_safe_cache_lookup(HangingCache(), None, "tenant:a", timeout_s=0.05)
    assert v.hit is False and v.reason == "cache_error_safe_miss"


async def test_cache_store_failure_is_swallowed_as_not_stored() -> None:
    req = ChatCompletionRequest.model_validate(
        {"model": "cognyx-auto", "messages": [{"role": "user", "content": "x"}]}
    )
    assert await fail_safe_cache_store(BrokenCache(), req, "tenant:a", "text") is False


async def test_router_failure_goes_direct_strong_never_small() -> None:
    d = await fail_safe_route(BrokenRouter(), None, None, timeout_s=1.0, policy_version="p1")
    assert d.route == "strong"
    assert d.reason == "router_failed_direct_strong"
    assert d.p_small_success is None


async def test_router_timeout_goes_direct_strong() -> None:
    class Slow:
        async def decide(self, request, features):  # type: ignore[no-untyped-def]
            await asyncio.sleep(10)

    d = await fail_safe_route(Slow(), None, None, timeout_s=0.05, policy_version="p1")  # type: ignore[arg-type]
    assert d.route == "strong"


async def test_a_healthy_router_decision_passes_through_untouched() -> None:
    d = await fail_safe_route(SmallRouter(), None, None, timeout_s=1.0, policy_version="p1")
    assert d.route == "small"


async def test_judge_failure_falls_back_to_the_caller_supplied_escalation() -> None:
    async def judge() -> str:
        raise RuntimeError("judge model crashed")

    assert await guarded_call(judge, timeout_s=1.0, fallback="escalate") == "escalate"

    async def slow_judge() -> str:
        await asyncio.sleep(10)
        return "accept"

    assert await guarded_call(slow_judge, timeout_s=0.05, fallback="escalate") == "escalate"


async def test_guarded_call_never_swallows_cancellation() -> None:
    async def forever() -> str:
        await asyncio.sleep(10)
        return "x"

    task = asyncio.create_task(guarded_call(forever, timeout_s=5.0, fallback="fb"))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# --- cancelled stream and client disconnect ----------------------------------


async def test_cancelled_stream_closes_upstream_and_releases_the_slot() -> None:
    inner = FakeProvider()
    g = guarded(inner)
    got: list[str] = []

    async def consume() -> None:
        async for ev in g.stream(REQ, Deadline.after(5.0)):
            if ev.delta:
                got.append(ev.delta)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    assert g.admission.in_flight == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)
    assert inner.stream_closed is True  # upstream generator was closed
    assert g.admission.in_flight == 0
    assert g.breaker.failures == 0  # a client cancel is not a provider failure
    assert got  # some tokens had flowed before the cancel


async def test_client_disconnect_cancels_upstream_generate() -> None:
    inner = FakeProvider(forever=5.0)
    g = guarded(inner)
    disconnected = {"v": False}

    async def is_disconnected() -> bool:
        return disconnected["v"]

    async def flip() -> None:
        await asyncio.sleep(0.05)
        disconnected["v"] = True

    flipper = asyncio.create_task(flip())
    with pytest.raises(ClientDisconnectedError):
        await race_disconnect(g.generate(REQ, Deadline.after(5.0)), is_disconnected, poll_s=0.01)
    await flipper
    assert inner.cancelled == 1
    assert g.admission.in_flight == 0


async def test_stream_failure_mid_flight_is_an_error_not_a_splice() -> None:
    class Dies(FakeProvider):
        async def stream(self, request: ProviderRequest, deadline: Deadline):  # type: ignore[override]
            yield StreamEvent(delta="partial ")
            raise ProviderError("connection reset")

    g = guarded(Dies())
    seen: list[str] = []
    with pytest.raises(ProviderError):
        async for ev in g.stream(REQ, Deadline.after(5.0)):
            if ev.delta:
                seen.append(ev.delta)
    assert seen == ["partial "]  # nothing from any other model was appended


# --- saturation: a bounded queue and admission control ------------------------


async def test_saturated_queue_sheds_with_429_and_retry_guidance() -> None:
    inner = FakeProvider(forever=0.2)
    g = guarded(inner, max_concurrency=2, max_queue=3)

    results = await asyncio.gather(
        *(g.generate(REQ, Deadline.after(10.0)) for _ in range(10)), return_exceptions=True
    )
    shed = [r for r in results if isinstance(r, ProviderSaturatedError)]
    served = [r for r in results if isinstance(r, CompletionResult)]
    assert len(served) == 5  # 2 in flight + 3 queued
    assert len(shed) == 5
    stats = g.stats()
    assert stats["peak_queue_depth"] <= 3  # the queue never grew past its bound
    assert stats["shed_total"] == 5
    assert g.admission.queue_depth == 0 and g.admission.in_flight == 0  # drained

    err = to_gateway_error(shed[0])
    assert err.status == 429 and err.code == "rate_limited"
    assert int(err.headers["retry-after"]) >= 1


async def test_queue_wait_respects_the_request_deadline() -> None:
    inner = FakeProvider(forever=1.0)
    g = guarded(inner, max_concurrency=1, max_queue=5)
    first = asyncio.create_task(g.generate(REQ, Deadline.after(10.0)))
    await asyncio.sleep(0.01)
    with pytest.raises(ProviderTimeoutError):
        await g.generate(REQ, Deadline.after(0.05))  # waits in the queue, then times out
    await first
    assert g.admission.queue_depth == 0


async def test_error_mapping_is_typed_and_client_safe() -> None:
    assert to_gateway_error(CircuitOpenError("open")).code == "provider_unavailable"
    assert to_gateway_error(ProviderTimeoutError("t")).code == "deadline_exceeded"
    assert to_gateway_error(ProviderError("boom http://x")).code == "provider_error"
    assert "http://x" not in to_gateway_error(ProviderError("boom http://x")).message
