"""Merge wiring (docs/runbook.md section 6): the seams the three tracks left unconnected.

Track C shipped `auth.py`, `policies.py` and `reliability.py` standalone and did not edit
`chat.py` or the frozen `main.py`. These tests pin the wiring itself: that the request path
and the operator endpoints agree on ONE tenant scope scheme, that a key's scopes are
enforced, that quotas and budgets are applied, and that provider saturation surfaces as the
429 with retry guidance J06 requires rather than a bare 502.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_sdk import BODY, FakeCascade, auth

from app.api import admin
from app.auth import KeyStore
from app.config import Settings
from app.main import build_provider, create_app

KEYS = ("sk-alpha-11111111", "sk-beta-22222222")


def wired(cascade: FakeCascade | None = None, **settings: Any) -> tuple[Any, TestClient]:
    s = replace(Settings(), api_keys=KEYS, **settings)
    app = create_app(s)
    if cascade is not None:
        app.state.cascade = cascade
    return app, TestClient(app)


# --- one tenant scope scheme -------------------------------------------------


def test_chat_stamps_the_tenant_scope_app_auth_derives() -> None:
    """chat.py and admin.py must derive the SAME scope from the same key, or a caller cannot
    read their own traces without a legacy bridge in admin."""
    app, client = wired(FakeCascade())
    resp = client.post(
        "/v1/chat/completions", json=BODY, headers={**auth(KEYS[0]), "x-request-id": "rid_scope"}
    )
    assert resp.status_code == 200
    rows = app.state.ledger.attempts_for("rid_scope")
    assert rows, "the request must have left a ledger row"
    expected = KeyStore.from_plain_keys(KEYS).authenticate(f"Bearer {KEYS[0]}", "chat")
    assert rows[0].tenant_scope == expected.tenant_scope


def test_admin_needs_no_legacy_scope_bridge() -> None:
    """The visible set is exactly the caller's own scope: no scope derived from key material."""
    _, client = wired(FakeCascade())
    store = KeyStore.from_plain_keys(KEYS)
    principal = store.authenticate(f"Bearer {KEYS[0]}", "traces")

    class Req:
        headers = {"authorization": f"Bearer {KEYS[0]}"}

    assert admin._visible_scopes(Req(), principal) == {principal.tenant_scope}  # type: ignore[arg-type]


def test_a_caller_can_read_its_own_trace_and_not_anothers() -> None:
    app, client = wired(FakeCascade())
    client.post(
        "/v1/chat/completions", json=BODY, headers={**auth(KEYS[0]), "x-request-id": "rid_mine"}
    )
    mine = client.get("/api/traces/rid_mine", headers=auth(KEYS[0]))
    theirs = client.get("/api/traces/rid_mine", headers=auth(KEYS[1]))
    assert mine.status_code == 200 and theirs.status_code == 200
    assert mine.json()["attempts"], "a caller must be able to read its own trace"
    assert theirs.json()["attempts"] == [], "another tenant must see no attempts at all"
    assert app.state.ledger.attempts_for("rid_mine"), "the row exists; it is only not visible"


# --- scopes are enforced on the chat route -----------------------------------


def test_a_key_without_the_chat_scope_is_forbidden() -> None:
    app, client = wired(FakeCascade())
    store = KeyStore()
    store.add("sk-metrics-only-3333", tenant="observer", scopes={"metrics"})
    app.state.key_store = store
    resp = client.post("/v1/chat/completions", json=BODY, headers=auth("sk-metrics-only-3333"))
    assert resp.status_code == 403, resp.text
    assert resp.json()["error"]["code"] == "forbidden"
    assert "sk-metrics-only" not in resp.text, "an error must never echo key material"


def test_an_unknown_key_is_unauthorized_and_never_reaches_the_cascade() -> None:
    cascade = FakeCascade()
    _, client = wired(cascade)
    resp = client.post("/v1/chat/completions", json=BODY, headers=auth("sk-not-a-key"))
    assert resp.status_code == 401
    assert cascade.calls == 0


# --- policies: size caps, quotas, budgets ------------------------------------


def test_an_oversized_context_is_413_before_any_provider_call() -> None:
    cascade = FakeCascade()
    _, client = wired(cascade)
    big = {"model": "cognyx-auto", "messages": [{"role": "user", "content": "x" * 120_000}]}
    resp = client.post("/v1/chat/completions", json=big, headers=auth(KEYS[0]))
    assert resp.status_code == 413, resp.text
    assert resp.json()["error"]["code"] == "payload_too_large"
    assert cascade.calls == 0, "a rejected request must never reach a provider"


def test_an_over_cap_output_request_is_rejected_not_clamped() -> None:
    """policies.check_limits rejects rather than silently clamping: a client that asked for
    more than the cap should know it will not get it.

    10_000 is deliberately BELOW the frozen schema's own le=32_000 ceiling, so this exercises
    the policy cap (Limits.max_output_tokens) and not the schema edge.
    """
    cascade = FakeCascade()
    _, client = wired(cascade)
    resp = client.post(
        "/v1/chat/completions",
        json={**BODY, "max_completion_tokens": 10_000},
        headers=auth(KEYS[0]),
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["error"]["param"] == "max_completion_tokens"
    assert cascade.calls == 0


def test_the_request_quota_is_enforced_per_tenant_with_retry_after() -> None:
    from app.policies import Limits, RateLimiter, RequestPolicy

    cascade = FakeCascade()
    app, client = wired(cascade)
    app.state.admission = RequestPolicy(
        limits=Limits(),
        rate=RateLimiter(requests_per_minute=2, tokens_per_minute=10_000_000),
    )
    body = {"model": "cognyx-auto", "messages": [{"role": "user", "content": "unique one"}]}
    codes = [
        client.post(
            "/v1/chat/completions",
            json={**body, "messages": [{"role": "user", "content": f"q{i}"}]},
            headers=auth(KEYS[0]),
        ).status_code
        for i in range(3)
    ]
    assert codes[:2] == [200, 200], codes
    assert codes[2] == 429, codes
    limited = client.post("/v1/chat/completions", json=body, headers=auth(KEYS[0]))
    assert limited.json()["error"]["code"] == "rate_limited"
    assert limited.headers.get("retry-after"), "a 429 must tell the client when to retry"
    other = client.post("/v1/chat/completions", json=body, headers=auth(KEYS[1]))
    assert other.status_code == 200, "one tenant's quota must not spend another's"


def test_a_tenant_budget_cap_refuses_the_request_before_spending() -> None:
    from app.policies import BudgetGuard

    cascade = FakeCascade()
    app, client = wired(cascade)
    app.state.budgets = BudgetGuard({}, default_cap_usd=0.0)
    resp = client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0]))
    assert resp.status_code == 429, resp.text
    assert resp.json()["error"]["code"] == "budget_exhausted"
    assert cascade.calls == 0, "the reservation is taken BEFORE the provider call"


def test_a_reservation_is_always_settled_and_an_unknown_actual_is_not_a_free_request() -> None:
    """The fixture cascade reports cost_usd=None, so the actual is unknown. policies keeps the
    reservation as spend in that case: the conservative reading, never a silent zero."""
    from app.policies import BudgetGuard

    app, client = wired(FakeCascade())
    guard = BudgetGuard({}, default_cap_usd=10.0)
    app.state.budgets = guard
    resp = client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0]))
    assert resp.status_code == 200, resp.text
    assert guard.history, "every reservation must be settled and recorded"
    record = guard.history[-1]
    assert record.estimate_usd > 0
    assert record.actual_usd is None, "the fixture reports no cost"
    snap = guard.snapshot(record.tenant)
    assert snap["reserved_usd"] == 0.0, "no reservation may be left open"
    assert snap["spent_usd"] == record.estimate_usd, "unknown actual bills the reservation"


# --- reliability: a guarded provider's refusals are typed --------------------


def test_provider_saturation_is_a_429_with_retry_after_not_a_502() -> None:
    """J06 wants retry guidance. Without reliability.to_gateway_error a saturated gateway
    surfaces as a bare provider_error 502 and a client has nothing to back off on."""
    from app.reliability import ProviderSaturatedError

    _, client = wired(FakeCascade(raises=ProviderSaturatedError("saturated", retry_after_s=2.0)))
    resp = client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0]))
    assert resp.status_code == 429, resp.text
    assert resp.json()["error"]["code"] == "rate_limited"
    assert resp.headers.get("retry-after") == "2"


def test_an_open_circuit_is_a_503_and_never_a_weaker_model() -> None:
    from app.reliability import CircuitOpenError

    cascade = FakeCascade(raises=CircuitOpenError("breaker open"))
    _, client = wired(cascade)
    resp = client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0]))
    assert resp.status_code == 503, resp.text
    assert resp.json()["error"]["code"] == "provider_unavailable"


def test_a_provider_refusal_is_still_recorded_as_a_paid_attempt() -> None:
    from app.reliability import ProviderSaturatedError

    app, client = wired(FakeCascade(raises=ProviderSaturatedError("saturated")))
    client.post(
        "/v1/chat/completions", json=BODY, headers={**auth(KEYS[0]), "x-request-id": "rid_sat"}
    )
    rows = app.state.ledger.attempts_for("rid_sat")
    assert rows and rows[0].status == "error", "a failed attempt still gets a ledger row"


# --- telemetry: the request path feeds the metrics the dashboard reads -------


def test_a_served_request_reaches_the_metrics_the_dashboard_reads() -> None:
    app, client = wired(FakeCascade())
    assert client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0])).status_code == 200
    snap = app.state.telemetry_metrics.snapshot("replay")
    assert snap["requests"] == 1, snap
    assert snap["execution_mode"] == "replay"
    assert snap["completion_latency_ms"]["n"] == 1


def test_a_typed_error_is_counted_as_a_failure_not_dropped() -> None:
    from app.reliability import CircuitOpenError

    app, client = wired(FakeCascade(raises=CircuitOpenError("breaker open")))
    assert client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0])).status_code == 503
    snap = app.state.telemetry_metrics.snapshot("replay")
    assert snap["requests"] == 1, "a failed request is still a request"
    assert snap["errors_by_code"] == {"provider_unavailable": 1}, snap


def test_the_prometheus_endpoint_exposes_what_the_request_path_recorded() -> None:
    from app.auth import KeyStore

    app, client = wired(FakeCascade())
    store = KeyStore()
    store.add("sk-ops-99999999", tenant="ops", scopes={"chat", "metrics", "admin"})
    app.state.key_store = store
    assert client.post(
        "/v1/chat/completions", json=BODY, headers=auth("sk-ops-99999999")
    ).status_code == 200
    body = client.get("/metrics", headers=auth("sk-ops-99999999")).text
    assert 'cognyx_requests_total{mode="replay"' in body, body[:400]


# --- an admin key has to be configurable, or the operator views are unreachable ---------


def test_an_admin_key_can_be_configured_so_the_all_tenants_view_is_reachable() -> None:
    """COGNYX_API_KEYS deliberately grants DEFAULT_KEY_SCOPES and never admin, so with only
    that setting /metrics and the all-tenants dashboard view cannot be reached by anyone."""
    s = replace(Settings(), api_keys=KEYS, admin_api_keys=("sk-ops-33333333",))
    app = create_app(s)
    app.state.cascade = FakeCascade()
    client = TestClient(app)

    assert client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0])).status_code == 200
    assert client.get("/api/metrics/summary?scope=all", headers=auth(KEYS[0])).status_code == 403
    allowed = client.get("/api/metrics/summary?scope=all", headers=auth("sk-ops-33333333"))
    assert allowed.status_code == 200, allowed.text
    assert allowed.json()["sample_count"] >= 1, "the admin view sees another tenant's rows"
    assert client.get("/metrics", headers=auth("sk-ops-33333333")).status_code == 200


def test_an_admin_key_is_a_separate_tenant_and_does_not_inherit_rows() -> None:
    s = replace(Settings(), api_keys=KEYS, admin_api_keys=("sk-ops-33333333",))
    app = create_app(s)
    app.state.cascade = FakeCascade()
    client = TestClient(app)
    client.post(
        "/v1/chat/completions", json=BODY, headers={**auth(KEYS[0]), "x-request-id": "rid_t"}
    )
    scoped = client.get("/api/traces/rid_t", headers=auth("sk-ops-33333333"))
    assert scoped.json()["attempts"] == [], "admin is a tenant too: no implicit cross-read"


# --- the gateway must actually run the verified cascade ----------------------


def test_a_verifiable_request_drafts_with_the_small_model_and_serves_it() -> None:
    """main.py shipped StrongOnlyCascade, so the gateway never drafted: J04 was built and
    left off the request path. A request whose output a validator CAN check must be
    attempted on the small model first."""
    s = replace(Settings(), api_keys=KEYS, execution_mode="replay")
    app = create_app(s)
    recorded = _record_models(app)
    client = TestClient(app)
    body = {
        "model": "cognyx-auto",
        "messages": [{"role": "user", "content": "Give me a JSON object."}],
        "response_format": {"type": "json_object"},
    }
    resp = client.post("/v1/chat/completions", json=body, headers=auth(KEYS[0]))
    assert resp.status_code == 200, resp.text
    assert recorded and recorded[0] == s.small_model, recorded


def test_an_unverifiable_request_never_pays_for_a_doomed_draft() -> None:
    s = replace(Settings(), api_keys=KEYS, execution_mode="replay")
    app = create_app(s)
    recorded = _record_models(app)
    client = TestClient(app)
    resp = client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0]))
    assert resp.status_code == 200, resp.text
    assert recorded == [s.strong_model], recorded


def _record_models(app: Any) -> list[str]:
    """Swap in a provider that answers everything and remembers which model was asked."""
    from app.providers.base import CompletionResult, Timings

    seen: list[str] = []

    class Recorder:
        async def generate(self, request: Any, deadline: Any) -> CompletionResult:
            seen.append(request.model_id)
            return CompletionResult(
                model_id=request.model_id,
                model_revision=request.model_revision,
                text='{"ok": true}',
                finish_reason="stop",
                input_tokens=5,
                output_tokens=3,
                harness_overhead_tokens=0,
                cost_usd=None,
                usage_source="fixture",
                execution_mode="replay",
                timings=Timings(),
            )

        async def stream(self, request: Any, deadline: Any):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        async def health(self):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
            return None

    # The same builders main.py uses, so this exercises production wiring and not a
    # test-only path through it.
    from app.main import build_cascade, build_router

    app.state.router = build_router(app.state.settings)
    app.state.cascade = build_cascade(Recorder(), app.state.settings)
    return seen


# --- client-supplied request ids are attacker-controlled ---------------------


def test_an_oversized_client_request_id_is_replaced_not_echoed() -> None:
    """Measured before the fix: a 100,000 character x-request-id was accepted, echoed back
    in full, and stored as a ledger row key. It is client input, so it is bounded."""
    _, client = wired(FakeCascade())
    huge = "A" * 100_000
    resp = client.post(
        "/v1/chat/completions", json=BODY, headers={**auth(KEYS[0]), "x-request-id": huge}
    )
    assert resp.status_code == 200
    echoed = resp.headers["x-request-id"]
    assert len(echoed) <= 128, len(echoed)
    assert echoed != huge


def test_a_request_id_with_control_or_exotic_characters_is_replaced() -> None:
    _, client = wired(FakeCascade())
    for bad in ("abc\tdef", "id with spaces", "../../etc/passwd", "a\x00b"):
        resp = client.post(
            "/v1/chat/completions", json=BODY, headers={**auth(KEYS[0]), "x-request-id": bad}
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["x-request-id"] != bad, bad


def test_a_sane_client_request_id_is_still_honoured() -> None:
    """Correlation is the point of the header: a reasonable id must survive."""
    app, client = wired(FakeCascade())
    rid = "req_from-client.123"
    resp = client.post(
        "/v1/chat/completions", json=BODY, headers={**auth(KEYS[0]), "x-request-id": rid}
    )
    assert resp.headers["x-request-id"] == rid
    assert app.state.ledger.attempts_for(rid)


# --- the cascade's own failure must be typed, and its spend must be recorded --


def test_a_cascade_failure_is_a_typed_error_not_a_500() -> None:
    """Measured against the running gateway: VerifiedCascade raises CascadeError, which
    chat.py did not catch, so a failed cascade escaped as an untyped 500 with a traceback.
    The gateway returns a typed error for every failure (PRD section 4)."""
    from app.cascade.engine import CascadeError

    _, client = wired(FakeCascade(raises=CascadeError("provider_error", "the strong model failed")))
    resp = client.post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0]))
    assert resp.status_code == 502, resp.text
    assert resp.json()["error"]["code"] == "provider_error"
    assert "Traceback" not in resp.text


def test_a_cascade_failure_still_records_the_attempts_it_paid_for() -> None:
    """CascadeError carries every attempt precisely so discarded spend is not lost. Before
    the fix the exception escaped and the ledger held nothing at all."""
    from app.cascade.engine import CascadeError
    from app.providers.base import CompletionResult, Timings

    draft = CompletionResult(
        model_id="claude-haiku-5-5",
        model_revision="rev",
        text="not json",
        finish_reason="stop",
        input_tokens=7,
        output_tokens=3,
        harness_overhead_tokens=19_000,
        cost_usd=0.004,
        usage_source="provider",
        execution_mode="replay",
        timings=Timings(),
    )
    err = CascadeError("provider_error", "the strong model failed")
    err.attempts = (draft,)  # type: ignore[attr-defined]
    err.attempt_roles = ("small_draft",)  # type: ignore[attr-defined]

    app, client = wired(FakeCascade(raises=err))
    client.post(
        "/v1/chat/completions", json=BODY, headers={**auth(KEYS[0]), "x-request-id": "rid_casc"}
    )
    rows = app.state.ledger.attempts_for("rid_casc")
    assert rows, "a draft that was paid for and discarded is still spend"
    assert rows[0].model_id == "claude-haiku-5-5"
    assert rows[0].cost_usd == 0.004


def test_a_missing_replay_entry_is_reported_as_replay_miss_not_provider_error() -> None:
    """Prime directive 3: a missing replay entry is an explicit error, never a synthesized
    answer. It was explicit, but the cascade flattened it to provider_error, hiding the
    dedicated code and making a missing fixture look like a provider outage."""
    from app.cascade.engine import CascadeConfig, VerifiedCascade
    from app.cascade.judge import DeterministicJudge
    from app.providers.replay import ReplayAdapter

    s = replace(Settings(), api_keys=KEYS, execution_mode="replay")
    app = create_app(s)
    empty = ReplayAdapter()  # nothing recorded at all
    app.state.cascade = VerifiedCascade(
        small=empty,
        strong=empty,
        judge=DeterministicJudge(),
        config=CascadeConfig(small_model_id=s.small_model, strong_model_id=s.strong_model),
    )
    resp = TestClient(app).post("/v1/chat/completions", json=BODY, headers=auth(KEYS[0]))
    assert resp.json()["error"]["code"] == "replay_miss", resp.text
    assert resp.status_code == 502


# --- the OpenAI-compatible provider has to be selectable ---------------------


def test_live_mode_can_be_pointed_at_an_openai_compatible_upstream() -> None:
    """An adapter nobody can select is the same defect as a cascade nobody can reach."""
    from app.providers.openai_compatible import OpenAiCompatibleAdapter

    s = replace(
        Settings(),
        execution_mode="live",
        provider="openai_compatible",
        upstreams=(("local", "http://localhost:11434/v1"),),
        upstream="local",
        upstream_api_key="sk-test-key-1234",
    )
    adapter, name = build_provider(s)
    assert isinstance(adapter, OpenAiCompatibleAdapter)
    assert name == "openai_compatible"


def test_replay_stays_the_default_so_a_fresh_clone_calls_nothing() -> None:
    adapter, name = build_provider(replace(Settings()))
    assert name == "replay"


def test_the_claude_cli_remains_the_default_live_provider() -> None:
    adapter, name = build_provider(replace(Settings(), execution_mode="live"))
    assert name == "claude_cli"


def test_a_missing_upstream_key_fails_loudly_not_silently() -> None:
    s = replace(
        Settings(),
        execution_mode="live",
        provider="openai_compatible",
        upstreams=(("local", "http://localhost:11434/v1"),),
        upstream="local",
        upstream_api_key="",
    )
    with pytest.raises(ValueError, match="COGNYX_UPSTREAM_API_KEY"):
        build_provider(s)


def test_an_upstream_name_that_is_not_configured_fails_at_startup() -> None:
    from app.auth import GatewayError

    s = replace(
        Settings(),
        execution_mode="live",
        provider="openai_compatible",
        upstreams=(("local", "http://localhost:11434/v1"),),
        upstream="somewhere-else",
        upstream_api_key="sk-test-key-1234",
    )
    with pytest.raises((GatewayError, ValueError)):
        build_provider(s)
