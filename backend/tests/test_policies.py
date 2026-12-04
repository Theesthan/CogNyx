"""Quotas, size caps, budget reservations, upstream allowlist, log policy (PRD J06)."""

from __future__ import annotations

import pytest

from app.analytics.reports import DEFAULT_PRICE_TABLE
from app.auth import GatewayError
from app.policies import (
    BudgetGuard,
    Limits,
    LogPolicy,
    RateLimiter,
    UpstreamAllowlist,
    check_limits,
    conservative_token_estimate,
    estimate_reservation_usd,
    safe_log_fields,
)
from app.schemas import ChatCompletionRequest


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def req(content: str = "hi", max_tokens: int | None = None) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": "cognyx-auto",
            "messages": [{"role": "user", "content": content}],
            "max_completion_tokens": max_tokens,
        }
    )


# --- size limits -------------------------------------------------------------


def test_body_over_cap_is_413() -> None:
    with pytest.raises(GatewayError) as e:
        check_limits(req(), body_bytes=300_000, limits=Limits(max_body_bytes=256_000))
    assert e.value.status == 413 and e.value.code == "payload_too_large"


def test_context_over_cap_is_413() -> None:
    with pytest.raises(GatewayError) as e:
        check_limits(req("x" * 5000), body_bytes=5100, limits=Limits(max_context_chars=1000))
    assert e.value.status == 413
    assert "context" in e.value.message


def test_output_request_over_cap_is_rejected_not_silently_clamped() -> None:
    with pytest.raises(GatewayError) as e:
        check_limits(req(max_tokens=9000), body_bytes=100, limits=Limits(max_output_tokens=4096))
    assert e.value.status == 400 and e.value.param == "max_completion_tokens"


def test_effective_output_defaults_to_the_cap() -> None:
    assert check_limits(req(), body_bytes=100, limits=Limits(max_output_tokens=4096)) == 4096
    assert check_limits(req(max_tokens=50), body_bytes=100, limits=Limits()) == 50


# --- rate and token quotas ---------------------------------------------------


def test_request_rate_limit_returns_429_with_retry_guidance() -> None:
    clock = Clock()
    rl = RateLimiter(requests_per_minute=2, tokens_per_minute=10_000, clock=clock)
    rl.acquire("t1", tokens=10)
    rl.acquire("t1", tokens=10)
    with pytest.raises(GatewayError) as e:
        rl.acquire("t1", tokens=10)
    assert e.value.status == 429 and e.value.code == "rate_limited"
    retry = int(e.value.headers["retry-after"])
    assert 1 <= retry <= 60


def test_bucket_refills_with_time() -> None:
    clock = Clock()
    rl = RateLimiter(requests_per_minute=1, tokens_per_minute=10_000, clock=clock)
    rl.acquire("t1", tokens=1)
    with pytest.raises(GatewayError):
        rl.acquire("t1", tokens=1)
    clock.t += 61
    rl.acquire("t1", tokens=1)


def test_token_quota_is_separate_from_request_quota() -> None:
    rl = RateLimiter(requests_per_minute=100, tokens_per_minute=1000, clock=Clock())
    rl.acquire("t1", tokens=900)
    with pytest.raises(GatewayError) as e:
        rl.acquire("t1", tokens=900)
    assert e.value.code == "rate_limited" and "token" in e.value.message


def test_quotas_are_per_tenant() -> None:
    rl = RateLimiter(requests_per_minute=1, tokens_per_minute=1000, clock=Clock())
    rl.acquire("a", tokens=1)
    rl.acquire("b", tokens=1)  # tenant b is untouched by tenant a
    with pytest.raises(GatewayError):
        rl.acquire("a", tokens=1)


def test_rejected_request_does_not_consume_tokens() -> None:
    rl = RateLimiter(requests_per_minute=1, tokens_per_minute=1000, clock=Clock())
    rl.acquire("a", tokens=500)
    with pytest.raises(GatewayError):
        rl.acquire("a", tokens=500)  # request quota hit
    assert rl.snapshot("a")["tokens_available"] == pytest.approx(500, abs=1)


# --- budgets -----------------------------------------------------------------


def test_budget_reserves_before_the_call_and_settles_to_actual() -> None:
    g = BudgetGuard({"t": 1.00})
    res = g.reserve("t", 0.40)
    assert g.snapshot("t")["reserved_usd"] == pytest.approx(0.40)
    g.settle(res, actual_usd=0.10)
    snap = g.snapshot("t")
    assert snap["reserved_usd"] == 0.0
    assert snap["spent_usd"] == pytest.approx(0.10)
    assert g.history[-1].estimate_usd == pytest.approx(0.40)
    assert g.history[-1].actual_usd == pytest.approx(0.10)


def test_budget_exhaustion_counts_outstanding_reservations() -> None:
    g = BudgetGuard({"t": 1.00})
    g.reserve("t", 0.60)
    with pytest.raises(GatewayError) as e:
        g.reserve("t", 0.60)  # 0.60 reserved + 0.60 > 1.00
    assert e.value.code == "budget_exhausted" and e.value.status == 429


def test_unknown_actual_cost_keeps_the_reservation_as_spend() -> None:
    g = BudgetGuard({"t": 1.00})
    res = g.reserve("t", 0.30)
    g.settle(res, actual_usd=None)  # never silently zero
    assert g.snapshot("t")["spent_usd"] == pytest.approx(0.30)
    assert g.history[-1].actual_usd is None


def test_release_returns_an_unused_reservation() -> None:
    g = BudgetGuard({"t": 1.00})
    res = g.reserve("t", 0.30)
    g.release(res)
    assert g.snapshot("t") == {"cap_usd": 1.0, "spent_usd": 0.0, "reserved_usd": 0.0}


def test_tenant_without_a_cap_is_refused_not_unlimited() -> None:
    g = BudgetGuard({"t": 1.00})
    with pytest.raises(GatewayError) as e:
        g.reserve("stranger", 0.01)
    assert e.value.code == "budget_exhausted"


def test_double_settle_is_ignored() -> None:
    g = BudgetGuard({"t": 1.00})
    res = g.reserve("t", 0.30)
    g.settle(res, actual_usd=0.05)
    g.settle(res, actual_usd=0.05)
    assert g.snapshot("t")["spent_usd"] == pytest.approx(0.05)


def test_reservation_estimate_is_worst_case_and_includes_harness() -> None:
    est_tokens = conservative_token_estimate("x" * 300)
    assert est_tokens >= 100  # never below chars/3
    usd = estimate_reservation_usd(
        DEFAULT_PRICE_TABLE,
        "claude-sonnet-5-5",
        input_tokens=est_tokens,
        max_output_tokens=1000,
        harness_overhead_tokens=20_000,
    )
    expected = ((est_tokens + 20_000) * 2.0 + 1000 * 10.0) / 1e6
    assert usd == pytest.approx(expected)


def test_reservation_for_an_unpriced_model_fails_closed() -> None:
    with pytest.raises(GatewayError) as e:
        estimate_reservation_usd(
            DEFAULT_PRICE_TABLE,
            "mystery",
            input_tokens=10,
            max_output_tokens=10,
            harness_overhead_tokens=0,
        )
    assert e.value.code == "budget_exhausted"


# --- upstream allowlist ------------------------------------------------------


def test_upstream_is_resolved_by_name_from_config_only() -> None:
    allow = UpstreamAllowlist({"ollama": "http://127.0.0.1:11434"})
    assert allow.url_for("ollama") == "http://127.0.0.1:11434"
    with pytest.raises(GatewayError):
        allow.url_for("http://evil.example")  # a request-supplied value is never a URL


@pytest.mark.parametrize(
    "url",
    [
        "http://evil.example/v1",
        "http://127.0.0.1:9999/v1",  # right host, wrong port
        "https://127.0.0.1:11434/v1",  # right host, wrong scheme
        "http://127.0.0.1.evil.example:11434/",
        "http://user@127.0.0.1:11434@evil.example/",
        "file:///etc/passwd",
    ],
)
def test_urls_outside_the_allowlist_are_refused(url: str) -> None:
    allow = UpstreamAllowlist({"ollama": "http://127.0.0.1:11434"})
    with pytest.raises(GatewayError):
        allow.assert_allowed(url)


def test_allowed_url_with_a_path_passes() -> None:
    allow = UpstreamAllowlist({"ollama": "http://127.0.0.1:11434"})
    allow.assert_allowed("http://127.0.0.1:11434/v1/chat/completions")


# --- logging policy ----------------------------------------------------------


def test_logs_carry_no_raw_prompt_by_default() -> None:
    fields = safe_log_fields("req_1", "tenant:a", "my secret prompt text", LogPolicy())
    assert "my secret prompt" not in repr(fields)
    assert fields["prompt_chars"] == len("my secret prompt text")
    assert len(str(fields["prompt_sha256_prefix"])) == 12
    assert "prompt" not in fields


def test_prompt_logging_is_opt_in_and_still_redacted() -> None:
    fields = safe_log_fields(
        "req_1", "tenant:a", "use Bearer abc123token please", LogPolicy(log_prompts=True)
    )
    assert "abc123token" not in repr(fields)
    assert "prompt" in fields
