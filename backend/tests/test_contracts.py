"""U0 contract tests. These freeze the seams the three tracks build against.

Written before the implementation (TDD). If a test here needs to change, a frozen
contract is changing, which stops every track and goes through the maintainer.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

# --- schemas -----------------------------------------------------------------


def test_supported_request_parses() -> None:
    from app.schemas import ChatCompletionRequest

    req = ChatCompletionRequest.model_validate(
        {
            "model": "cognyx-auto",
            "messages": [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "2+2?"},
            ],
            "temperature": 0.0,
            "stream": False,
        }
    )
    assert req.model == "cognyx-auto"
    assert len(req.messages) == 2
    assert req.stream is False


@pytest.mark.parametrize(
    "payload",
    [
        # tools are out of scope and must be rejected, never ignored
        {"tools": [{"type": "function", "function": {"name": "f"}}]},
        # n > 1 is out of scope
        {"n": 2},
        # multimodal content is out of scope
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]},
        # unknown fields must not be silently dropped
        {"frequency_penalty": 0.5},
    ],
)
def test_unsupported_parameters_are_rejected(payload: dict[str, object]) -> None:
    from app.schemas import ChatCompletionRequest

    base: dict[str, object] = {
        "model": "cognyx-auto",
        "messages": [{"role": "user", "content": "hi"}],
    }
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({**base, **payload})


def test_empty_messages_is_rejected() -> None:
    from app.schemas import ChatCompletionRequest

    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"model": "cognyx-auto", "messages": []})


# --- the ledger row ----------------------------------------------------------

# PRD section 5 (J05) field list, verbatim, plus harness_overhead_tokens per ADR 0001.
LEDGER_FIELDS = {
    "attempt_id",
    "request_id",
    "tenant_scope",
    "mode",
    "role",
    "model_id",
    "provider",
    "input_tokens",
    "output_tokens",
    "harness_overhead_tokens",
    "usage_source",
    "price_table_version",
    "actual_or_estimated",
    "cost_usd",
    "started",
    "finished",
    "status",
}


def test_attempt_row_has_exactly_the_prd_fields() -> None:
    from app.schemas import AttemptRecord

    assert set(AttemptRecord.model_fields) == LEDGER_FIELDS


def test_ledger_writes_and_reads_back_every_attempt(tmp_path: object) -> None:
    from app.analytics.ledger import Ledger
    from app.schemas import AttemptRecord

    ledger = Ledger(path=":memory:")
    row = AttemptRecord(
        attempt_id="a1",
        request_id="r1",
        tenant_scope="t1",
        mode="replay",
        role="small_draft",
        model_id="claude-haiku-5-5",
        provider="claude_cli",
        input_tokens=10,
        output_tokens=5,
        harness_overhead_tokens=19636,
        usage_source="provider",
        price_table_version="2026-12-04",
        actual_or_estimated="actual",
        cost_usd=0.0039,
        started=1.0,
        finished=2.0,
        status="rejected",
    )
    ledger.write_attempt(row)
    back = ledger.attempts_for("r1")
    assert len(back) == 1
    # a rejected draft still costs: the row must survive rejection
    assert back[0].status == "rejected"
    assert back[0].cost_usd == pytest.approx(0.0039)
    assert back[0].harness_overhead_tokens == 19636


def test_unknown_cost_is_never_silently_zero() -> None:
    from app.schemas import AttemptRecord

    row = AttemptRecord(
        attempt_id="a2",
        request_id="r2",
        tenant_scope="t1",
        mode="live",
        role="strong_direct",
        model_id="m",
        provider="p",
        input_tokens=1,
        output_tokens=1,
        harness_overhead_tokens=0,
        usage_source="unknown",
        price_table_version="2026-12-04",
        actual_or_estimated="estimated",
        cost_usd=None,
        started=1.0,
        finished=2.0,
        status="ok",
    )
    # None means unknown. It must not coerce to 0.0, which would understate spend.
    assert row.cost_usd is None


# --- the provider interface --------------------------------------------------


def test_provider_adapter_surface() -> None:
    from app.providers.base import ProviderAdapter

    for name in ("generate", "stream", "health", "estimate_cost"):
        assert hasattr(ProviderAdapter, name), name


def test_deadline_is_monotonic_and_expires() -> None:
    from app.providers.base import Deadline

    d = Deadline.after(seconds=0.05)
    assert d.remaining() > 0
    assert not d.expired()
    time.sleep(0.06)
    assert d.expired()
    assert d.remaining() == 0.0


async def test_replay_adapter_errors_on_a_missing_entry() -> None:
    from app.providers.base import Deadline, ProviderRequest
    from app.providers.replay import ReplayAdapter, ReplayMissError

    adapter = ReplayAdapter(entries={})
    req = ProviderRequest(
        model_id="claude-haiku-5-5",
        model_revision="r1",
        messages=[{"role": "user", "content": "unseen prompt"}],
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=16,
        stop=None,
        response_format=None,
    )
    # A missing replay entry is an explicit error, never a synthesized answer.
    with pytest.raises(ReplayMissError):
        await adapter.generate(req, Deadline.after(seconds=1))


async def test_replay_adapter_returns_a_labeled_result() -> None:
    from app.providers.base import Deadline, ProviderRequest
    from app.providers.replay import ReplayAdapter

    req = ProviderRequest(
        model_id="claude-haiku-5-5",
        model_revision="r1",
        messages=[{"role": "user", "content": "2+2?"}],
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=16,
        stop=None,
        response_format=None,
    )
    adapter = ReplayAdapter(entries={})
    adapter.record(req, text="4", input_tokens=7, output_tokens=1)
    result = await adapter.generate(req, Deadline.after(seconds=1))
    assert result.text == "4"
    assert result.execution_mode == "replay"
    assert result.usage_source == "fixture"


# --- the three seams ---------------------------------------------------------


async def test_default_cache_always_misses_and_says_why() -> None:
    from app.cache import NoOpCache

    verdict = await NoOpCache().lookup(request=None, tenant_scope="t1")
    assert verdict.hit is False
    assert verdict.reason == "cache_disabled"


async def test_default_router_sends_everything_to_strong_with_a_reason() -> None:
    from app.router import DirectStrongRouter

    decision = await DirectStrongRouter().decide(request=None, features=None)
    assert decision.route == "strong"
    assert decision.p_small_success is None
    assert decision.reason == "router_not_configured"


def test_seam_protocols_exist() -> None:
    from app.cache import CacheBackend
    from app.cascade import Cascade
    from app.router import Router

    assert hasattr(CacheBackend, "lookup")
    assert hasattr(Router, "decide")
    assert hasattr(Cascade, "run")


# --- the app wiring ----------------------------------------------------------


@pytest.fixture()
def client() -> TestClient:
    from app.main import create_app

    return TestClient(create_app())


def test_health_endpoints(client: TestClient) -> None:
    assert client.get("/health/live").status_code == 200
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json()["execution_mode"] in {"live", "replay"}


def test_models_endpoint_lists_aliases_without_provider_secrets(client: TestClient) -> None:
    body = client.get("/v1/models").json()
    ids = {m["id"] for m in body["data"]}
    assert "cognyx-auto" in ids
    blob = str(body).lower()
    for leak in ("api_key", "authorization", "token", "secret"):
        assert leak not in blob


def test_end_to_end_replay_completion_writes_a_ledger_row(client: TestClient) -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "cognyx-auto",
            "messages": [{"role": "user", "content": "2+2?"}],
            "temperature": 0.0,
        },
        headers={"authorization": "Bearer test-key"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    request_id = resp.headers["x-request-id"]

    trace = client.get(
        f"/api/traces/{request_id}", headers={"authorization": "Bearer test-key"}
    ).json()
    assert trace["attempts"], "every request must leave at least one attempt row"
    assert trace["execution_mode"] == "replay"


def test_unsupported_parameter_returns_400_not_a_silent_success(client: TestClient) -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "cognyx-auto",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
        },
        headers={"authorization": "Bearer test-key"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "unsupported_parameter"
