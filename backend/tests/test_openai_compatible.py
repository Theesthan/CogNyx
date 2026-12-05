"""The OpenAI-compatible provider adapter.

Why this exists: the only live adapter was the Claude CLI, which needs that CLI installed
and logged in and carries ~19.6k tokens of harness preamble per call (ADR 0001). Anyone
holding an ordinary API key could not use the gateway at all. This adapter reaches any
OpenAI-shaped `/v1/chat/completions`: OpenAI, Anthropic's compatibility endpoint, Ollama,
vLLM, OpenRouter, LM Studio.

Two project rules drive the design and are tested here rather than assumed:
the upstream is selected by NAME from an allowlist and never by a URL from a request, and
an API key never reaches an error, a log or a repr.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from app.policies import UpstreamAllowlist
from app.providers.base import Deadline, ProviderError, ProviderRequest

pytestmark = pytest.mark.asyncio

KEY = "sk-test-not-a-real-key-99999"
ALLOWLIST = UpstreamAllowlist(
    {"openai": "https://api.openai.com/v1", "local": "http://localhost:11434/v1"}
)


def request(**over: Any) -> ProviderRequest:
    base: dict[str, Any] = {
        "model_id": "gpt-oss-20b",
        "model_revision": "rev",
        "messages": [{"role": "user", "content": "2+2?"}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_output_tokens": 64,
        "stop": None,
        "response_format": None,
    }
    return ProviderRequest(**{**base, **over})


def envelope(
    text: str = "4",
    finish: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 7,
    cached: int | None = None,
) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "gpt-oss-20b",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}
        ],
        "usage": usage,
    }


def adapter_with(handler: Any, **kw: Any):  # type: ignore[no-untyped-def]
    from app.providers.openai_compatible import OpenAiCompatibleAdapter

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAiCompatibleAdapter(
        upstream=kw.pop("upstream", "openai"),
        allowlist=kw.pop("allowlist", ALLOWLIST),
        api_key=kw.pop("api_key", KEY),
        client=client,
        **kw,
    )


# --- the happy path ----------------------------------------------------------


async def test_a_successful_completion_carries_provider_usage() -> None:
    adapter = adapter_with(lambda req: httpx.Response(200, json=envelope()))
    result = await adapter.generate(request(), Deadline.after(30))
    assert result.text == "4"
    assert result.finish_reason == "stop"
    assert result.input_tokens == 100
    assert result.output_tokens == 7
    assert result.usage_source == "provider"
    assert result.execution_mode == "live"
    assert result.harness_overhead_tokens == 0, "there is no CLI preamble on this path"


async def test_the_request_body_is_the_openai_shape() -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        import json as _json

        seen.update(_json.loads(req.content))
        seen["_url"] = str(req.url)
        seen["_auth"] = req.headers.get("authorization", "")
        return httpx.Response(200, json=envelope())

    adapter = adapter_with(handler)
    await adapter.generate(request(), Deadline.after(30))
    assert seen["_url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["model"] == "gpt-oss-20b"
    assert seen["messages"] == [{"role": "user", "content": "2+2?"}]
    assert seen["max_tokens"] == 64
    assert seen["_auth"] == f"Bearer {KEY}"


async def test_an_unpriced_model_reports_no_cost_rather_than_zero() -> None:
    adapter = adapter_with(lambda req: httpx.Response(200, json=envelope()))
    result = await adapter.generate(request(), Deadline.after(30))
    assert result.cost_usd is None, "an unknown cost is never 0.0"


async def test_a_priced_model_reports_a_modeled_cost() -> None:
    adapter = adapter_with(lambda req: httpx.Response(200, json=envelope()))
    result = await adapter.generate(request(model_id="claude-haiku-5-5"), Deadline.after(30))
    assert result.cost_usd == pytest.approx(100 * 0.10 / 1e6 + 7 * 0.50 / 1e6)
    assert result.usage_source == "provider", "the TOKENS came from the provider"


# --- the upstream is never taken from a request ------------------------------


async def test_an_unknown_upstream_name_is_refused() -> None:
    from app.auth import GatewayError

    with pytest.raises((GatewayError, ValueError)):
        adapter_with(lambda req: httpx.Response(200, json=envelope()), upstream="not-configured")


async def test_a_raw_url_is_not_accepted_as_an_upstream_name() -> None:
    """The rule is that a request selects a NAME. A URL must never be reachable this way."""
    from app.auth import GatewayError

    with pytest.raises((GatewayError, ValueError)):
        adapter_with(
            lambda req: httpx.Response(200, json=envelope()),
            upstream="https://attacker.example.com/v1",
        )


# --- failures are typed, and never invent text -------------------------------


async def test_an_http_error_raises_and_never_invents_text() -> None:
    adapter = adapter_with(lambda req: httpx.Response(500, json={"error": {"message": "boom"}}))
    with pytest.raises(ProviderError):
        await adapter.generate(request(), Deadline.after(30))


async def test_an_api_key_never_reaches_the_error_text() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        # A provider that echoes the key back in its error body: it must not pass through.
        return httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}})

    adapter = adapter_with(handler)
    with pytest.raises(ProviderError) as caught:
        await adapter.generate(request(), Deadline.after(30))
    assert KEY not in str(caught.value)


async def test_an_expired_deadline_spends_nothing() -> None:
    calls: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=envelope())

    adapter = adapter_with(handler)
    with pytest.raises(ProviderError):
        await adapter.generate(request(), Deadline.after(0))
    assert calls == [], "an expired deadline must not reach the provider"


async def test_a_transport_timeout_is_a_deadline_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=req)

    adapter = adapter_with(handler)
    with pytest.raises(ProviderError, match="deadline"):
        await adapter.generate(request(), Deadline.after(30))


async def test_a_malformed_envelope_raises_rather_than_guessing() -> None:
    for bad in ({}, {"choices": []}, {"choices": [{"message": {}}]}):
        adapter = adapter_with(lambda req, b=bad: httpx.Response(200, json=b))
        with pytest.raises(ProviderError):
            await adapter.generate(request(), Deadline.after(30))


# --- tool calls are out of contract, and say so ------------------------------


async def test_a_tool_call_finish_is_a_typed_error_not_an_empty_answer() -> None:
    """CompletionResult is a frozen contract carrying `text` and no tool calls. Returning
    an empty string for a tool-call turn would hand the cascade something to validate that
    the model never meant as its answer, so this fails closed and names the reason."""
    body = envelope(text="", finish="tool_calls")
    body["choices"][0]["message"] = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "1"}],
    }
    adapter = adapter_with(lambda req: httpx.Response(200, json=body))
    with pytest.raises(ProviderError, match="tool call"):
        await adapter.generate(request(), Deadline.after(30))


async def test_finish_reasons_map_onto_the_frozen_vocabulary() -> None:
    cases = (("stop", "stop"), ("length", "length"), ("content_filter", "content_filter"))
    for upstream_reason, expected in cases:
        adapter = adapter_with(
            lambda req, r=upstream_reason: httpx.Response(200, json=envelope(finish=r))
        )
        result = await adapter.generate(request(), Deadline.after(30))
        assert result.finish_reason == expected


# --- cache telemetry ---------------------------------------------------------


async def test_cached_prompt_tokens_are_reported_without_double_counting() -> None:
    """OpenAI counts cached tokens INSIDE prompt_tokens. Adding them again would inflate
    the input count and the modelled cost."""
    from app.analytics.cache_diagnostics import CacheObservation

    seen: list[CacheObservation] = []
    adapter = adapter_with(
        lambda req: httpx.Response(200, json=envelope(prompt_tokens=100, cached=80)),
        on_observation=seen.append,
    )
    result = await adapter.generate(request(), Deadline.after(30))
    assert result.input_tokens == 100
    assert seen[0].cache_read_tokens == 80


async def test_a_provider_that_reports_no_cache_field_reads_as_zero_not_unknown() -> None:
    from app.analytics.cache_diagnostics import CacheObservation

    seen: list[CacheObservation] = []
    adapter = adapter_with(
        lambda req: httpx.Response(200, json=envelope()), on_observation=seen.append
    )
    await adapter.generate(request(), Deadline.after(30))
    assert seen[0].cache_read_tokens == 0


async def test_health_reports_the_upstream_without_leaking_the_key() -> None:
    adapter = adapter_with(lambda req: httpx.Response(200, json={"data": []}))
    status = await adapter.health()
    assert status.execution_mode == "live"
    assert KEY not in status.detail


# --- per-call telemetry must not live on a shared adapter --------------------


async def test_concurrent_calls_each_report_their_own_cache_read() -> None:
    """One adapter serves every request. Stashing the last call's cache reading on the
    instance loses it the moment two requests overlap, and the load harness runs at
    concurrency 50, so the diagnostic would silently attribute B's number to A."""
    import asyncio

    from app.analytics.cache_diagnostics import CacheObservation

    gate = asyncio.Event()

    async def handler(req: httpx.Request) -> httpx.Response:
        import json as _json

        body = _json.loads(req.content)
        slow = body["messages"][-1]["content"] == "slow"
        if slow:
            await gate.wait()  # finishes AFTER the fast call has come and gone
            return httpx.Response(200, json=envelope(prompt_tokens=1000, cached=900))
        gate.set()
        return httpx.Response(200, json=envelope(prompt_tokens=1000, cached=10))

    seen: list[CacheObservation] = []
    adapter = adapter_with(handler, on_observation=seen.append)
    slow_req = request(messages=[{"role": "user", "content": "slow"}])
    fast_req = request(messages=[{"role": "user", "content": "fast"}])
    await asyncio.gather(
        adapter.generate(slow_req, Deadline.after(30)),
        adapter.generate(fast_req, Deadline.after(30)),
    )
    assert sorted(o.cache_read_tokens for o in seen) == [10, 900], seen
    assert all(o.input_tokens == 1000 for o in seen)


async def test_the_observation_carries_the_stable_system_prefix() -> None:
    from app.analytics.cache_diagnostics import CacheObservation

    seen: list[CacheObservation] = []
    adapter = adapter_with(
        lambda req: httpx.Response(200, json=envelope()), on_observation=seen.append
    )
    await adapter.generate(
        request(
            messages=[
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "2+2?"},
            ]
        ),
        Deadline.after(30),
    )
    assert len(seen) == 1
    assert seen[0].prefix == "You are terse."
    assert seen[0].model_id == "gpt-oss-20b"


async def test_no_observation_sink_means_no_bookkeeping() -> None:
    adapter = adapter_with(lambda req: httpx.Response(200, json=envelope()))
    result = await adapter.generate(request(), Deadline.after(30))
    assert result.text == "4"
