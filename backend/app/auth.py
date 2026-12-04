"""Scoped API keys, tenant scope and credential redaction (PRD J06).

Standalone on purpose: the maintainer wires `require_scope` or `authenticate_request` into
`chat.py` at merge time. Nothing here calls a provider, so an auth failure can never reach
one.

Design points:

- Keys are stored as SHA-256 digests and looked up by digest. The raw key is never kept,
  never logged and never echoed in an error.
- The tenant scope is derived from the key record, never from key material, so a scope
  string in a ledger row or a trace leaks nothing about the secret.
- With no keys configured the gateway is in explicit loopback mode (principal "local").
  The moment one key exists, anonymous access is gone.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from fastapi import Request
from fastapi.responses import JSONResponse

from app.schemas import ErrorBody, ErrorCode, ErrorResponse

SCOPE_CHAT = "chat"
SCOPE_TRACES = "traces"
SCOPE_METRICS = "metrics"
SCOPE_ADMIN = "admin"
ALL_SCOPES = frozenset({SCOPE_CHAT, SCOPE_TRACES, SCOPE_METRICS, SCOPE_ADMIN})
# Keys that arrive as a bare list (COGNYX_API_KEYS) get these, never admin.
DEFAULT_KEY_SCOPES = frozenset({SCOPE_CHAT, SCOPE_TRACES, SCOPE_METRICS})

LOOPBACK_TENANT = "local"

_STATUS_FOR_CODE: dict[str, int] = {
    "unauthorized": 401,
    "forbidden": 403,
    "payload_too_large": 413,
    "invalid_request": 400,
    "rate_limited": 429,
    "budget_exhausted": 429,
    "provider_unavailable": 503,
    "provider_error": 502,
    "deadline_exceeded": 504,
    "replay_miss": 502,
}


class GatewayError(Exception):
    """A typed, client-safe error. The message must never contain a secret or a prompt."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message
        self.param = param
        self.status = _STATUS_FOR_CODE[code]
        self.headers = headers or {}

    def to_response(self) -> JSONResponse:
        body = ErrorResponse(
            error=ErrorBody(code=self.code, message=self.message, param=self.param)
        )
        return JSONResponse(
            status_code=self.status, content=body.model_dump(), headers=self.headers
        )


class AuthError(GatewayError):
    """401 for a missing or unknown key, 403 for a known key without the needed scope."""


def auth_error_handler(request: Request, exc: AuthError) -> JSONResponse:
    return exc.to_response()


def hash_key(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Principal:
    tenant_scope: str
    key_id: str
    scopes: frozenset[str]


@dataclass(frozen=True)
class _KeyRecord:
    key_id: str
    tenant: str
    scopes: frozenset[str]


class KeyStore:
    def __init__(self) -> None:
        self._by_digest: dict[str, _KeyRecord] = {}

    @classmethod
    def from_plain_keys(cls, keys: Iterable[str], admin_keys: Iterable[str] = ()) -> KeyStore:
        """Bare keys (COGNYX_API_KEYS) get DEFAULT_KEY_SCOPES and never admin. One tenant per
        key, derived from the digest so it reveals nothing about the key.

        `admin_keys` (COGNYX_ADMIN_API_KEYS) get every scope, because /metrics and the
        all-tenants dashboard view are otherwise unreachable in any configuration. An admin
        key is still its OWN tenant: the admin scope widens what it may read explicitly
        (`?scope=all`), it does not silently fold another tenant's rows into its own view.
        """
        store = cls()
        for key in keys:
            digest = hash_key(key)
            store.add(key, tenant=f"k{digest[:12]}", scopes=DEFAULT_KEY_SCOPES)
        for key in admin_keys:
            digest = hash_key(key)
            store.add(key, tenant=f"k{digest[:12]}", scopes=ALL_SCOPES)
        return store

    def add(self, secret: str, *, tenant: str, scopes: Iterable[str]) -> None:
        unknown = set(scopes) - ALL_SCOPES
        if unknown:
            msg = f"unknown scopes: {sorted(unknown)}"
            raise ValueError(msg)
        if not secret or not tenant:
            msg = "a key needs a non-empty secret and tenant"
            raise ValueError(msg)
        digest = hash_key(secret)
        self._by_digest[digest] = _KeyRecord(
            key_id=f"key_{digest[:8]}", tenant=tenant, scopes=frozenset(scopes)
        )

    @property
    def is_open(self) -> bool:
        """True only in loopback mode: no key has ever been configured."""
        return not self._by_digest

    def authenticate(self, header: str | None, required_scope: str) -> Principal:
        if self.is_open:
            return Principal(LOOPBACK_TENANT, "loopback", ALL_SCOPES)
        token = ""
        if header and header.startswith("Bearer "):
            token = header[len("Bearer ") :].strip()
        if not token:
            raise AuthError("unauthorized", "a bearer API key is required")
        record = self._by_digest.get(hash_key(token))
        if record is None:
            raise AuthError("unauthorized", "unknown API key")
        if required_scope not in record.scopes:
            raise AuthError("forbidden", f"this key lacks the {required_scope!r} scope")
        return Principal(f"tenant:{record.tenant}", record.key_id, record.scopes)


def key_store_for(request: Request) -> KeyStore:
    """The store on app.state if one was installed, else one built from Settings.api_keys."""
    state = request.app.state
    existing = getattr(state, "key_store", None)
    if isinstance(existing, KeyStore):
        return existing
    store = KeyStore.from_plain_keys(
        getattr(state.settings, "api_keys", ()), getattr(state.settings, "admin_api_keys", ())
    )
    state.key_store = store
    return store


def authenticate_request(request: Request, required_scope: str) -> Principal | JSONResponse:
    """Drop-in for chat.authorize(): returns a Principal, or the typed error response."""
    try:
        return key_store_for(request).authenticate(
            request.headers.get("authorization"), required_scope
        )
    except AuthError as exc:
        return exc.to_response()


def require_scope(
    scope: str, store_provider: Callable[[], KeyStore] | None = None
) -> Callable[[Request], Principal]:
    """FastAPI dependency. Raises AuthError (register `auth_error_handler` for the typed
    body); the endpoint body, and so the provider, never runs on failure."""

    def dependency(request: Request) -> Principal:
        store = store_provider() if store_provider else key_store_for(request)
        return store.authenticate(request.headers.get("authorization"), scope)

    return dependency


# --- redaction ---------------------------------------------------------------

_REDACTED = "[REDACTED]"
_PATTERNS = (
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(
        r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret|password)\b"
        r"""["']?\s*[:=]\s*["']?[^\s,"'}]+"""
    ),
)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    out = text
    for secret in extra_secrets:
        if secret:
            out = out.replace(secret, _REDACTED)
    for pattern in _PATTERNS:
        out = pattern.sub(_REDACTED, out)
    return out


class RedactingFilter(logging.Filter):
    """Attach to a logger or handler: every record is redacted before it is emitted."""

    def __init__(self, extra_secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._extra = tuple(extra_secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_secrets(record.getMessage(), self._extra)
        record.args = None
        return True
