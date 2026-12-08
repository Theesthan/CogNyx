"""Admin endpoints: metrics summary, cost report, traces. Tenant-scoped, no prompt text,
no provider endpoint or key. Written before the implementation (TDD)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.analytics.metrics import Metrics, RequestEvent
from app.analytics.reports import DEFAULT_PRICE_TABLE
from app.auth import KeyStore
from app.config import Settings
from app.main import create_app
from app.schemas import AttemptRecord

ACME = "acme-key-0123456789"
BETA = "beta-key-9876543210"
OPS = "ops-key-5555555555"


@pytest.fixture
def app_and_client() -> tuple[Any, TestClient, KeyStore]:
    app = create_app(Settings(api_keys=()))
    store = KeyStore()
    store.add(ACME, tenant="acme", scopes={"chat", "traces", "metrics"})
    store.add(BETA, tenant="beta", scopes={"chat", "traces", "metrics"})
    store.add(OPS, tenant="ops", scopes={"chat", "traces", "metrics", "admin"})
    app.state.key_store = store
    return app, TestClient(app), store


def auth(key: str) -> dict[str, str]:
    return {"authorization": f"Bearer {key}"}


def row(scope: str, **kw: Any) -> AttemptRecord:
    base: dict[str, Any] = {
        "attempt_id": kw.pop("aid"),
        "request_id": kw.pop("rid"),
        "tenant_scope": scope,
        "mode": "replay",
        "role": "strong_direct",
        "model_id": "claude-sonnet-5-5",
        "provider": "replay",
        "input_tokens": 10,
        "output_tokens": 5,
        "harness_overhead_tokens": 0,
        "usage_source": "fixture",
        "price_table_version": DEFAULT_PRICE_TABLE.version,
        "actual_or_estimated": "estimated",
        "cost_usd": None,
        "started": 100.0,
        "finished": 100.4,
        "status": "ok",
    }
    base.update(kw)
    return AttemptRecord(**base)


def seed(app: Any) -> None:
    app.state.ledger.write_attempt(row("tenant:acme", aid="a1", rid="req_acme_1"))
    app.state.ledger.write_attempt(row("tenant:acme", aid="a2", rid="req_acme_2"))
    app.state.ledger.write_attempt(row("tenant:beta", aid="b1", rid="req_beta_1"))


# --- auth and tenant scope ---------------------------------------------------


@pytest.mark.parametrize(
    "path", ["/api/metrics/summary", "/api/cost/report", "/api/requests/recent", "/api/traces/x"]
)
def test_admin_endpoints_require_a_key(app_and_client: Any, path: str) -> None:
    _, client, _ = app_and_client
    r = client.get(path)
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"


def test_summary_is_scoped_to_the_callers_tenant(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    seed(app)
    acme = client.get("/api/metrics/summary", headers=auth(ACME)).json()
    beta = client.get("/api/metrics/summary", headers=auth(BETA)).json()
    assert acme["sample_count"] == 2 and acme["n_requests"] == 2
    assert beta["sample_count"] == 1


def test_all_tenants_view_needs_the_admin_scope(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    seed(app)
    denied = client.get("/api/metrics/summary?scope=all", headers=auth(ACME))
    assert denied.status_code == 403
    allowed = client.get("/api/metrics/summary?scope=all", headers=auth(OPS)).json()
    assert allowed["sample_count"] == 3


def test_a_tenant_cannot_read_another_tenants_trace_and_cannot_tell_it_exists(
    app_and_client: Any,
) -> None:
    app, client, _ = app_and_client
    seed(app)
    foreign = client.get("/api/traces/req_acme_1", headers=auth(BETA)).json()
    missing = client.get("/api/traces/req_does_not_exist", headers=auth(BETA)).json()
    assert foreign["attempts"] == [] and missing["attempts"] == []
    assert foreign == {**missing, "request_id": "req_acme_1"}  # no existence oracle
    own = client.get("/api/traces/req_acme_1", headers=auth(ACME)).json()
    assert len(own["attempts"]) == 1


def test_recent_requests_are_tenant_scoped(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    seed(app)
    r = client.get("/api/requests/recent", headers=auth(BETA)).json()
    assert [x["request_id"] for x in r["requests"]] == ["req_beta_1"]


def _recent(client: TestClient, key: str, query: str = "") -> dict[str, dict[str, Any]]:
    body = client.get(f"/api/requests/recent{query}", headers=auth(key)).json()
    return {x["request_id"]: x for x in body["requests"]}


def test_recent_requests_carry_the_route_attempt_count_and_duration(app_and_client: Any) -> None:
    """A rejected draft then an ok escalation is ONE request, served by the strong model."""
    app, client, _ = app_and_client
    ledger = app.state.ledger
    ledger.write_attempt(
        row(
            "tenant:acme",
            aid="d1",
            rid="req_esc",
            role="small_draft",
            model_id="claude-haiku-5-5",
            status="rejected",
            started=200.0,
            finished=200.5,
        )
    )
    ledger.write_attempt(
        row(
            "tenant:acme",
            aid="s1",
            rid="req_esc",
            role="strong_escalated",
            started=200.6,
            finished=201.25,
        )
    )
    ledger.write_attempt(row("tenant:acme", aid="a1", rid="req_direct"))
    got = _recent(client, ACME)
    esc = got["req_esc"]
    assert esc["route"] == "strong_escalated" and esc["n_attempts"] == 2
    assert esc["duration_ms"] == pytest.approx(1250.0)
    assert esc["last_status"] == "ok" and esc["finished"] == 201.25 and esc["mode"] == "replay"
    direct = got["req_direct"]
    assert direct["route"] == "strong_direct" and direct["n_attempts"] == 1
    assert direct["duration_ms"] == pytest.approx(400.0)


def test_recent_route_facts_are_scoped_and_unserved_is_named(app_and_client: Any) -> None:
    """Another tenant's attempt under the same request id is neither counted nor timed."""
    app, client, _ = app_and_client
    ledger = app.state.ledger
    ledger.write_attempt(
        row("tenant:acme", aid="x1", rid="req_shared", status="error", started=10.0, finished=11.0)
    )
    ledger.write_attempt(row("tenant:beta", aid="x2", rid="req_shared", started=5.0, finished=30.0))
    acme = _recent(client, ACME)["req_shared"]
    assert acme["route"] == "unserved" and acme["n_attempts"] == 1
    assert acme["duration_ms"] == pytest.approx(1000.0)
    beta = _recent(client, BETA)["req_shared"]
    assert beta["route"] == "strong_direct" and beta["n_attempts"] == 1


def test_recent_requests_with_facts_are_still_bounded_by_limit(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    for i in range(5):
        app.state.ledger.write_attempt(
            row("tenant:acme", aid=f"l{i}", rid=f"req_{i}", started=i, finished=i + 0.5)
        )
    got = _recent(client, ACME, "?limit=2")
    assert list(got) == ["req_4", "req_3"]
    assert all({"route", "n_attempts", "duration_ms"} <= set(x) for x in got.values())


# --- summary content ---------------------------------------------------------


def test_summary_empty_state_has_no_numbers(app_and_client: Any) -> None:
    _, client, _ = app_and_client
    s = client.get("/api/metrics/summary", headers=auth(ACME)).json()
    assert s["sample_count"] == 0
    assert s["accepted_rate"]["value"] is None
    assert s["quality"]["q"] is None


def test_summary_states_mode_denominators_and_quality_coverage(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    seed(app)
    app.state.quality_labels = {"req_acme_1": 1.0}
    s = client.get("/api/metrics/summary", headers=auth(ACME)).json()
    assert s["execution_mode"] == "replay"
    assert s["quality"]["labeled"] == 1 and s["quality"]["denominator"] == 2
    assert s["cost_coverage"]["as_metered"]["known"] == 0
    assert "stage_quantiles" in s


def test_mixed_modes_without_a_choice_is_a_400(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    app.state.ledger.write_attempt(row("tenant:acme", aid="m1", rid="r_replay"))
    app.state.ledger.write_attempt(row("tenant:acme", aid="m2", rid="r_live", mode="live"))
    r = client.get("/api/metrics/summary", headers=auth(ACME))
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    ok = client.get("/api/metrics/summary?mode=live", headers=auth(ACME))
    assert ok.status_code == 200 and ok.json()["execution_mode"] == "live"


def test_bad_query_values_are_typed_400s(app_and_client: Any) -> None:
    _, client, _ = app_and_client
    assert client.get("/api/metrics/summary?mode=nonsense", headers=auth(ACME)).status_code == 400
    assert client.get("/api/metrics/summary?window_s=-5", headers=auth(ACME)).status_code == 400


def test_stage_quantiles_come_from_telemetry_for_admins_only(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    seed(app)
    m = Metrics()
    m.record_request(
        RequestEvent(
            request_id="r",
            mode="replay",
            route="strong",
            cache_result="miss",
            outcome="ok",
            error_code=None,
            escalated=False,
            accepted_small=False,
            stage_ms={"router": 3.0},
            total_ms=9.0,
            ttft_ms=None,
            finished_at=1.0,
        )
    )
    app.state.telemetry_metrics = m
    acme = client.get("/api/metrics/summary", headers=auth(ACME)).json()
    ops = client.get("/api/metrics/summary?scope=all", headers=auth(OPS)).json()
    assert acme["stage_quantiles"] is None  # process-wide aggregate: not shown to a tenant
    assert ops["stage_quantiles"]["stage_ms"]["router"]["p50"] == 3.0


# --- cost report -------------------------------------------------------------


def test_cost_report_has_two_columns_per_mode_and_no_blended_number(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    seed(app)
    doc = client.get("/api/cost/report", headers=auth(ACME)).json()
    rep = doc["reports"]["replay"]
    assert set(rep["columns"]) == {"as_metered", "modeled"}
    assert rep["columns"]["as_metered"]["c_total_usd"] is None  # nothing was metered
    assert rep["columns"]["modeled"]["c_total_usd"] is not None
    assert "c_total_usd" not in rep
    assert doc["comparison"] is None
    assert "baseline" in doc["comparison_note"]


# --- trace content: no prompt, no endpoint, no key ----------------------------


def test_trace_has_timeline_watermark_and_leaks_nothing(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    seed(app)
    r = client.get("/api/traces/req_acme_1", headers=auth(ACME))
    doc = r.json()
    assert doc["inspector"]["watermark"] == "REPLAY"
    assert doc["inspector"]["timeline"][0]["duration_ms"] == pytest.approx(400.0)
    blob = r.text.lower()
    for leak in (ACME.lower(), "http://", "https://", "prompt", "messages", "content"):
        assert leak not in blob


def test_a_scope_no_key_maps_to_is_readable_by_nobody(app_and_client: Any) -> None:
    """The U0 bridge that let `key:<first 8 chars>` rows through is gone (chat.py now stamps
    principal.tenant_scope). A row under any scope no live key derives is visible to no one,
    which is the fail-closed direction: an orphaned row never falls to the wrong tenant."""
    app, client, _ = app_and_client
    app.state.ledger.write_attempt(row(f"key:{ACME[:8]}", aid="l1", rid="req_legacy"))
    assert client.get("/api/traces/req_legacy", headers=auth(ACME)).json()["attempts"] == []
    assert client.get("/api/traces/req_legacy", headers=auth(BETA)).json()["attempts"] == []


# --- prometheus --------------------------------------------------------------


def test_metrics_endpoint_needs_telemetry_and_the_metrics_scope(app_and_client: Any) -> None:
    app, client, _ = app_and_client
    # create_app now always installs telemetry; an app built without it still 404s rather
    # than reporting an empty registry as if it were a measurement.
    app.state.telemetry_metrics = None
    assert client.get("/metrics", headers=auth(ACME)).status_code == 404
    app.state.telemetry_metrics = Metrics()
    assert client.get("/metrics").status_code == 401
    ok = client.get("/metrics", headers=auth(ACME))
    assert ok.status_code == 403  # process-wide aggregate: admin only
    full = client.get("/metrics", headers=auth(OPS))
    assert full.status_code == 200
    assert "cognyx_requests" in full.text
