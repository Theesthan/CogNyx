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

from fastapi.testclient import TestClient
from test_sdk import BODY, FakeCascade, auth

from app.api import admin
from app.auth import KeyStore
from app.config import Settings
from app.main import create_app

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
