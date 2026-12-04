"""Request policy for the gateway (PRD J06): size caps, per-tenant rate and token quotas,
budget reservations, the upstream allowlist and the logging policy.

Standalone and fully tested; the maintainer calls it from `chat.py` at merge time. Every
check raises a `GatewayError` carrying a typed code. Nothing here calls a provider.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from app.analytics.reports import PriceTable
from app.auth import GatewayError, redact_secrets
from app.schemas import ChatCompletionRequest

# --- size limits -------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    max_body_bytes: int = 256_000
    max_context_chars: int = 100_000
    max_output_tokens: int = 4_096


def conservative_token_estimate(chars: int | str) -> int:
    """chars / 3, rounded up. English text is nearer 4 chars per token, so this over-counts
    on purpose: a reservation must never be smaller than the real spend."""
    n = len(chars) if isinstance(chars, str) else chars
    return math.ceil(n / 3)


def check_limits(request: ChatCompletionRequest, *, body_bytes: int, limits: Limits) -> int:
    """Raises on a violation; returns the effective max output tokens.

    An over-cap output request is rejected, never silently clamped: a client that asked for
    more than the cap should know it will not get it.
    """
    if body_bytes > limits.max_body_bytes:
        msg = f"body exceeds {limits.max_body_bytes} bytes"
        raise GatewayError("payload_too_large", msg)
    context = sum(len(m.content) for m in request.messages)
    if context > limits.max_context_chars:
        msg = f"context exceeds {limits.max_context_chars} characters"
        raise GatewayError("payload_too_large", msg)
    asked = request.max_completion_tokens
    if asked is not None and asked > limits.max_output_tokens:
        msg = f"max_completion_tokens exceeds the cap of {limits.max_output_tokens}"
        raise GatewayError("invalid_request", msg, param="max_completion_tokens")
    return asked if asked is not None else limits.max_output_tokens


# --- rate and token quotas ---------------------------------------------------


@dataclass
class _Bucket:
    capacity: float
    available: float
    last: float

    def refill(self, now: float) -> None:
        rate = self.capacity / 60.0
        self.available = min(self.capacity, self.available + max(0.0, now - self.last) * rate)
        self.last = now

    def wait_for(self, amount: float) -> int:
        rate = self.capacity / 60.0
        return max(1, math.ceil((amount - self.available) / rate))


class RateLimiter:
    """Token buckets per tenant: one for requests, one for tokens. Tenants come from
    authenticated keys only, so the table is bounded by the number of configured keys."""

    def __init__(
        self,
        *,
        requests_per_minute: int,
        tokens_per_minute: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rpm = requests_per_minute
        self._tpm = tokens_per_minute
        self._clock = clock
        self._lock = threading.Lock()
        self._state: dict[str, tuple[_Bucket, _Bucket]] = {}

    def _buckets(self, tenant: str, now: float) -> tuple[_Bucket, _Bucket]:
        pair = self._state.get(tenant)
        if pair is None:
            pair = (
                _Bucket(self._rpm, self._rpm, now),
                _Bucket(self._tpm, self._tpm, now),
            )
            self._state[tenant] = pair
        pair[0].refill(now)
        pair[1].refill(now)
        return pair

    def acquire(self, tenant: str, *, tokens: int) -> None:
        with self._lock:
            req_b, tok_b = self._buckets(tenant, self._clock())
            if tokens > tok_b.capacity:
                msg = "request token estimate exceeds the per-minute token quota"
                raise GatewayError("payload_too_large", msg)
            if req_b.available < 1:
                wait = req_b.wait_for(1)
                raise GatewayError(
                    "rate_limited",
                    f"request quota exhausted; retry in {wait}s",
                    headers={"retry-after": str(wait)},
                )
            if tok_b.available < tokens:
                wait = tok_b.wait_for(tokens)
                raise GatewayError(
                    "rate_limited",
                    f"token quota exhausted; retry in {wait}s",
                    headers={"retry-after": str(wait)},
                )
            req_b.available -= 1
            tok_b.available -= tokens

    def snapshot(self, tenant: str) -> dict[str, float]:
        with self._lock:
            req_b, tok_b = self._buckets(tenant, self._clock())
            return {"requests_available": req_b.available, "tokens_available": tok_b.available}


# --- budgets -----------------------------------------------------------------


def estimate_reservation_usd(
    table: PriceTable,
    model_id: str,
    *,
    input_tokens: int,
    max_output_tokens: int,
    harness_overhead_tokens: int,
) -> float:
    """Worst case: every input token (harness preamble included, because the as-metered bill
    includes it) plus the full output cap. An unpriced model fails closed."""
    priced = table.cost(model_id, input_tokens + harness_overhead_tokens, max_output_tokens)
    if priced is None:
        msg = f"no price for model {model_id!r}; cannot reserve a budget"
        raise GatewayError("budget_exhausted", msg)
    return priced


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    tenant: str
    estimate_usd: float


@dataclass(frozen=True)
class BudgetRecord:
    """Estimate versus actual, kept for the audit trail. actual None means unknown."""

    tenant: str
    estimate_usd: float
    actual_usd: float | None


@dataclass
class _Account:
    cap: float
    spent: float = 0.0
    reserved: float = 0.0


@dataclass
class BudgetGuard:
    """Per-tenant spend caps.

    `caps_usd` names tenants explicitly. `default_cap_usd` gives every other tenant its own
    account at that cap, created on first use: tenant scopes are derived from key digests, so
    naming each one in configuration is impractical for the common "same cap for everyone"
    policy. A tenant with neither is refused, which is the fail-closed direction.
    """

    caps_usd: Mapping[str, float]
    default_cap_usd: float | None = None
    history: deque[BudgetRecord] = field(default_factory=lambda: deque(maxlen=10_000))

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._accounts = {t: _Account(cap=c) for t, c in self.caps_usd.items()}
        self._open: dict[str, Reservation] = {}

    def reserve(self, tenant: str, estimate_usd: float) -> Reservation:
        with self._lock:
            acct = self._accounts.get(tenant)
            if acct is None and self.default_cap_usd is not None:
                acct = self._accounts.setdefault(tenant, _Account(cap=self.default_cap_usd))
            if acct is None:
                raise GatewayError("budget_exhausted", "no budget is configured for this tenant")
            if acct.spent + acct.reserved + estimate_usd > acct.cap:
                raise GatewayError("budget_exhausted", "the tenant budget cap would be exceeded")
            res = Reservation(f"res_{uuid.uuid4().hex[:12]}", tenant, estimate_usd)
            acct.reserved += estimate_usd
            self._open[res.reservation_id] = res
            return res

    def settle(self, reservation: Reservation, actual_usd: float | None) -> None:
        """Replace the reservation with the actual cost. An unknown actual keeps the
        reservation as spend: the conservative reading, and never a silent zero."""
        with self._lock:
            if self._open.pop(reservation.reservation_id, None) is None:
                return
            acct = self._accounts[reservation.tenant]
            acct.reserved -= reservation.estimate_usd
            acct.spent += reservation.estimate_usd if actual_usd is None else actual_usd
            self.history.append(
                BudgetRecord(reservation.tenant, reservation.estimate_usd, actual_usd)
            )

    def release(self, reservation: Reservation) -> None:
        """Nothing was spent (for example a cache hit before any provider call)."""
        with self._lock:
            if self._open.pop(reservation.reservation_id, None) is not None:
                self._accounts[reservation.tenant].reserved -= reservation.estimate_usd

    def snapshot(self, tenant: str) -> dict[str, float]:
        with self._lock:
            a = self._accounts.get(tenant)
            if a is None:
                cap = self.default_cap_usd
                if cap is None:
                    return {}
                return {"cap_usd": cap, "spent_usd": 0.0, "reserved_usd": 0.0}
            return {"cap_usd": a.cap, "spent_usd": a.spent, "reserved_usd": a.reserved}


# --- upstream allowlist ------------------------------------------------------

_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin(url: str) -> tuple[str, str, int] | None:
    parts = urlsplit(url)
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname or "@" in parts.netloc:
        return None
    try:
        port = parts.port or _DEFAULT_PORTS[parts.scheme]
    except ValueError:
        return None
    return parts.scheme, parts.hostname.lower(), port


class UpstreamAllowlist:
    """Upstreams are named in configuration. A request can select a NAME, never a URL."""

    def __init__(self, upstreams: Mapping[str, str]) -> None:
        self._by_name = dict(upstreams)
        self._origins = {o for u in upstreams.values() if (o := _origin(u)) is not None}

    def url_for(self, name: str) -> str:
        try:
            return self._by_name[name]
        except KeyError:
            raise GatewayError("invalid_request", "unknown upstream") from None

    def assert_allowed(self, url: str) -> None:
        if _origin(url) not in self._origins:
            raise GatewayError("forbidden", "upstream URL is not on the allowlist")


# --- logging policy ----------------------------------------------------------


@dataclass(frozen=True)
class LogPolicy:
    log_prompts: bool = False


def safe_log_fields(
    request_id: str, tenant_scope: str, prompt: str, policy: LogPolicy
) -> dict[str, object]:
    """No raw prompt text by default: a short hash and a length let an operator correlate
    without being able to read user content. Opt-in text is still credential-redacted."""
    fields: dict[str, object] = {
        "request_id": request_id,
        "tenant_scope": tenant_scope,
        "prompt_chars": len(prompt),
        "prompt_sha256_prefix": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
    }
    if policy.log_prompts:
        fields["prompt"] = redact_secrets(prompt)
    return fields


# --- the admission decision --------------------------------------------------


@dataclass(frozen=True)
class RequestPolicy:
    """What `chat.py` consults at `app.state.admission`, before any cache or provider work.

    Size caps first, then the per-tenant request and token quotas. A refusal is a
    `GatewayError`, so it carries its own typed code, the offending parameter and any
    retry-after header: a quota refusal reaches the client as the 429 WITH retry guidance
    that J06 requires, not a bare 429.

    Budgets are deliberately not here. A reservation has a lifecycle (reserve, then settle
    against what was actually spent), so it cannot hide behind an allow/refuse seam;
    `chat.py` reserves after a cache miss and settles from the ledger.
    """

    limits: Limits
    rate: RateLimiter

    async def admit(
        self, tenant_scope: str, request: ChatCompletionRequest, *, body_bytes: int
    ) -> GatewayError | None:
        try:
            max_out = check_limits(request, body_bytes=body_bytes, limits=self.limits)
            chars = sum(len(m.content) for m in request.messages)
            self.rate.acquire(tenant_scope, tokens=conservative_token_estimate(chars) + max_out)
        except GatewayError as exc:
            return exc
        return None
