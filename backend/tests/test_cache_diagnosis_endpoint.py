"""The cache diagnosis on the request path: a bounded store and an admin-only endpoint.

Retention, stated because it is a real decision: an observation holds the request's system
prompt so two prefixes can be compared byte by byte. That text lives in a BOUNDED, in-memory
ring, is never written to disk, never logged, and never leaves the endpoint unless an admin
explicitly asks for it. `COGNYX_CACHE_DIAGNOSTICS=off` turns the whole thing off.

Scope: the diagnosis is a process-wide aggregate across tenants, exactly like /metrics, so
it is admin-only for the same reason. A tenant must never read another tenant's prefix.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as app_main
from app.analytics.cache_diagnostics import CacheObservation, CacheObservationStore
from app.auth import KeyStore
from app.config import Settings
from app.main import build_provider, create_app

TENANT = "sk-tenant-11111111"
OPS = "sk-ops-22222222"


def obs(rid: str, prefix: str = "You are terse.", cached: int = 0) -> CacheObservation:
    return CacheObservation(
        request_id=rid,
        model_id="claude-sonnet-5-5",
        prefix=prefix,
        input_tokens=1000,
        cache_read_tokens=cached,
    )


def wired() -> tuple[Any, TestClient]:
    app = create_app(replace(Settings(), api_keys=(TENANT,), admin_api_keys=(OPS,)))
    store = KeyStore.from_plain_keys((TENANT,), (OPS,))
    app.state.key_store = store
    return app, TestClient(app)


def auth(key: str) -> dict[str, str]:
    return {"authorization": f"Bearer {key}"}


# --- the store is bounded ----------------------------------------------------


def test_the_store_is_bounded_and_drops_the_oldest() -> None:
    """An unbounded ring holding prompt text would grow without limit on a busy gateway."""
    store = CacheObservationStore(maxlen=3)
    for i in range(10):
        store.record(obs(f"r{i}"))
    kept = store.snapshot()
    assert len(kept) == 3
    assert [o.request_id for o in kept] == ["r7", "r8", "r9"]


def test_a_disabled_store_records_nothing() -> None:
    store = CacheObservationStore(maxlen=100, enabled=False)
    store.record(obs("r1"))
    assert store.snapshot() == []


# --- the endpoint is admin only ----------------------------------------------


def test_the_diagnosis_needs_a_key() -> None:
    _, client = wired()
    assert client.get("/api/cache/diagnosis").status_code == 401


def test_a_tenant_key_cannot_read_the_cross_tenant_diagnosis() -> None:
    """It aggregates every tenant's prefixes, so it is admin-only like /metrics."""
    _, client = wired()
    resp = client.get("/api/cache/diagnosis", headers=auth(TENANT))
    assert resp.status_code == 403, resp.text
    assert resp.json()["error"]["code"] == "forbidden"


def test_an_admin_key_reads_the_report_with_denominators() -> None:
    app, client = wired()
    app.state.cache_observations.record(obs("r1", cached=900))
    app.state.cache_observations.record(obs("r2", cached=0))
    doc = client.get("/api/cache/diagnosis", headers=auth(OPS)).json()
    assert doc["report"]["n"] == 2
    assert doc["report"]["hit_rate"] == {"numerator": 900, "denominator": 2000, "value": 0.45}


def test_an_empty_store_reports_no_rate_rather_than_zero() -> None:
    _, client = wired()
    doc = client.get("/api/cache/diagnosis", headers=auth(OPS)).json()
    assert doc["report"]["n"] == 0
    assert doc["report"]["hit_rate"]["value"] is None


# --- prompt text is withheld unless an admin asks ----------------------------


def test_the_invalidator_is_reported_without_the_prompt_text() -> None:
    app, client = wired()
    app.state.cache_observations.record(obs("r1", prefix="Session 11111. Be terse."))
    app.state.cache_observations.record(obs("r2", prefix="Session 22222. Be terse."))
    doc = client.get("/api/cache/diagnosis", headers=auth(OPS)).json()
    assert len(doc["invalidators"]) == 1
    hit = doc["invalidators"][0]
    assert hit["first_difference_at"] == len("Session ")
    assert hit["excerpt_a"] is None and hit["excerpt_b"] is None
    assert "Be terse" not in resp_text(doc)


def test_an_admin_can_opt_into_the_differing_text() -> None:
    app, client = wired()
    app.state.cache_observations.record(obs("r1", prefix="Session 11111. Be terse."))
    app.state.cache_observations.record(obs("r2", prefix="Session 22222. Be terse."))
    doc = client.get("/api/cache/diagnosis?reveal=true", headers=auth(OPS)).json()
    hit = doc["invalidators"][0]
    assert hit["excerpt_a"] is not None and "11111" in hit["excerpt_a"]


def resp_text(doc: dict[str, Any]) -> str:
    import json

    return json.dumps(doc)


# --- the provider actually feeds the store -----------------------------------


def test_create_app_installs_a_store_and_hands_the_provider_its_sink() -> None:
    """The recurring defect in this repo is a component that is built and never reached.
    This pins the wire itself, not just the pieces on either end of it."""
    settings = replace(
        Settings(),
        execution_mode="live",
        provider="openai_compatible",
        upstreams=(("local", "http://localhost:11434/v1"),),
        upstream="local",
        upstream_api_key="sk-test-key-1234",
    )
    app = create_app(settings)
    assert isinstance(app.state.cache_observations, CacheObservationStore)

    seen: list[CacheObservation] = []
    adapter, _ = build_provider(settings, on_observation=seen.append)
    adapter._on_observation(obs("r1"))  # type: ignore[attr-defined]
    assert seen and seen[0].request_id == "r1"


def test_diagnostics_can_be_turned_off_entirely() -> None:
    app = create_app(replace(Settings(), cache_diagnostics=False))
    app.state.cache_observations.record(obs("r1"))
    assert app.state.cache_observations.snapshot() == []


@pytest.mark.parametrize("reveal", ["true", "false"])
def test_the_endpoint_states_what_it_retains(reveal: str) -> None:
    _, client = wired()
    doc = client.get(f"/api/cache/diagnosis?reveal={reveal}", headers=auth(OPS)).json()
    assert "bounded" in doc["retention"].lower()


def test_the_dashboard_is_served_revalidating_so_an_edit_is_never_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measured in a browser: StaticFiles sent only an ETag, so the browser cached modules
    heuristically and kept running an old one across a hard reload AND a fresh tab. So the
    entry page is no-cache (a 304 is still allowed, a silent reuse is not). Vite's bundles
    under assets/ carry a content hash in their name, so a changed bundle is a new URL and
    the old one may be cached forever. Independent of whether a real build exists."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    (dist / "assets" / "index-abc123.js").write_text("export {};", encoding="utf-8")
    (dist / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    monkeypatch.setattr(app_main, "FRONTEND_DIR", dist)
    _, client = wired()
    for path in ("/dashboard/", "/dashboard/favicon.svg"):
        resp = client.get(path)
        assert resp.status_code == 200, path
        assert resp.headers.get("cache-control") == "no-cache", path
    asset = client.get("/dashboard/assets/index-abc123.js")
    assert asset.status_code == 200
    assert asset.headers.get("cache-control") == "public, max-age=31536000, immutable"


def test_the_dashboard_serves_the_vite_build_output() -> None:
    assert Path("frontend", "dist").parts[-2:] == app_main.FRONTEND_DIR.parts[-2:]


def test_without_a_build_the_dashboard_is_not_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_main, "FRONTEND_DIR", tmp_path / "missing")
    _, client = wired()
    assert client.get("/dashboard/").status_code == 404
