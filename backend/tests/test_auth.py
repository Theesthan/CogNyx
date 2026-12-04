"""Scoped API keys, tenant scope and credential redaction (PRD J06). TDD: written first."""

from __future__ import annotations

import logging

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.auth import (
    AuthError,
    KeyStore,
    Principal,
    RedactingFilter,
    auth_error_handler,
    hash_key,
    redact_secrets,
    require_scope,
)


def store() -> KeyStore:
    s = KeyStore()
    s.add("sk-acme-secret-1", tenant="acme", scopes={"chat", "traces"})
    s.add("sk-beta-secret-2", tenant="beta", scopes={"chat"})
    s.add("sk-ops-secret-3", tenant="ops", scopes={"chat", "traces", "metrics", "admin"})
    return s


def test_valid_key_yields_a_tenant_scoped_principal() -> None:
    p = store().authenticate("Bearer sk-acme-secret-1", "chat")
    assert isinstance(p, Principal)
    assert p.tenant_scope == "tenant:acme"
    assert "traces" in p.scopes


def test_keys_are_stored_hashed_never_raw() -> None:
    s = store()
    dump = repr(s.__dict__) + repr(vars(s))
    assert "sk-acme-secret-1" not in dump
    assert hash_key("sk-acme-secret-1") in dump


@pytest.mark.parametrize("header", [None, "", "Basic abc", "Bearer ", "Bearer wrong-key"])
def test_bad_or_missing_key_is_401(header: str | None) -> None:
    with pytest.raises(AuthError) as exc:
        store().authenticate(header, "chat")
    assert exc.value.status == 401
    assert exc.value.code == "unauthorized"


def test_missing_scope_is_403_not_401() -> None:
    with pytest.raises(AuthError) as exc:
        store().authenticate("Bearer sk-beta-secret-2", "traces")
    assert exc.value.status == 403 and exc.value.code == "forbidden"


def test_error_messages_never_echo_the_presented_key() -> None:
    with pytest.raises(AuthError) as exc:
        store().authenticate("Bearer sk-attacker-guess", "chat")
    assert "sk-attacker-guess" not in exc.value.message


def test_tenant_scope_does_not_leak_key_material() -> None:
    s = KeyStore.from_plain_keys(["sk-plain-key-xyz"])
    p = s.authenticate("Bearer sk-plain-key-xyz", "chat")
    assert "sk-plain" not in p.tenant_scope and "xyz" not in p.tenant_scope


def test_distinct_keys_get_distinct_tenants() -> None:
    s = KeyStore.from_plain_keys(["key-one-aaaa", "key-two-bbbb"])
    a = s.authenticate("Bearer key-one-aaaa", "chat")
    b = s.authenticate("Bearer key-two-bbbb", "chat")
    assert a.tenant_scope != b.tenant_scope


def test_no_keys_configured_is_explicit_loopback_mode() -> None:
    s = KeyStore()
    assert s.is_open
    p = s.authenticate(None, "admin")
    assert p.tenant_scope == "local" and p.key_id == "loopback"


def test_once_a_key_exists_anonymous_access_is_gone() -> None:
    s = KeyStore.from_plain_keys(["k-aaaaaaaa"])
    assert not s.is_open
    with pytest.raises(AuthError):
        s.authenticate(None, "chat")


def test_auth_failure_never_reaches_the_provider() -> None:
    calls: list[str] = []
    app = FastAPI()
    keys = store()
    app.add_exception_handler(AuthError, auth_error_handler)  # type: ignore[arg-type]

    @app.post("/provider-backed")
    async def endpoint(
        p: Principal = Depends(require_scope("chat", lambda: keys)),
    ) -> dict[str, str]:
        calls.append("provider")  # stands for the provider call
        return {"tenant": p.tenant_scope}

    client = TestClient(app)
    assert client.post("/provider-backed").status_code == 401
    r = client.post("/provider-backed", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    assert calls == []
    ok = client.post("/provider-backed", headers={"Authorization": "Bearer sk-acme-secret-1"})
    assert ok.status_code == 200 and ok.json() == {"tenant": "tenant:acme"}
    assert calls == ["provider"]


# --- redaction ---------------------------------------------------------------


def test_redact_secrets_masks_bearer_tokens_and_key_like_strings() -> None:
    text = "auth Bearer abc.DEF-123 and sk-ant-api03-ABCDEFGHIJ plus api_key=hunter2hunter2"
    out = redact_secrets(text)
    assert "abc.DEF-123" not in out
    assert "sk-ant-api03-ABCDEFGHIJ" not in out
    assert "hunter2hunter2" not in out
    assert "[REDACTED]" in out


def test_redact_secrets_masks_registered_secrets_exactly() -> None:
    out = redact_secrets("value is plainvalue99 here", extra_secrets=("plainvalue99",))
    assert "plainvalue99" not in out


def test_logging_filter_redacts_records(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("cognyx.test_redaction")
    logger.addFilter(RedactingFilter())
    with caplog.at_level(logging.INFO, logger="cognyx.test_redaction"):
        logger.info("calling upstream with %s", "Bearer supersecrettoken")
    assert "supersecrettoken" not in caplog.text
