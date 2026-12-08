"""Operator endpoints. Tenant-scoped, no prompt text, no provider endpoint or key.

- GET /api/traces/{request_id}: one request's attempts and the cascade inspector timeline.
- GET /api/requests/recent: the caller's most recent requests (feeds the inspector list).
- GET /api/metrics/summary: time range, sample count, mode, quantiles, coverage, with
  explicit denominators. An empty sample set returns no numbers, never zeros.
- GET /api/cost/report: the two-column cost report (ADR 0001), one report per execution mode.
- GET /metrics: Prometheus exposition. Admin only: it is a process-wide aggregate.

Auth comes from app.auth, not chat.py, so this file survives Track A rewriting chat.py.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from app.analytics.cache_diagnostics import cache_report, find_invalidators
from app.analytics.metrics import Metrics
from app.analytics.reports import cost_reports_by_mode
from app.analytics.summary import inspect_request, served_by, summarize_ledger
from app.auth import (
    SCOPE_ADMIN,
    SCOPE_METRICS,
    SCOPE_TRACES,
    GatewayError,
    Principal,
    authenticate_request,
)
from app.schemas import AttemptRecord

router = APIRouter()

_MODES = ("live", "replay")
_RECENT_DEFAULT = 50
_RECENT_MAX = 200


def _authenticate(request: Request, scope: str) -> Principal | JSONResponse:
    return authenticate_request(request, scope)


def _visible_scopes(request: Request, principal: Principal) -> set[str]:
    """The tenant scopes this caller may read: exactly its own.

    `chat.py` now stamps `principal.tenant_scope` through the same `app.auth` store, so no
    bridge is needed. The scope is derived from the key record, never from key material.
    """
    del request  # the caller's own scope is the whole answer
    return {principal.tenant_scope}


def _rows_for(request: Request, principal: Principal, *, all_tenants: bool) -> list[AttemptRecord]:
    rows = request.app.state.ledger.all_attempts()
    if all_tenants:
        return list(rows)
    visible = _visible_scopes(request, principal)
    return [r for r in rows if r.tenant_scope in visible]


def _query_mode(request: Request) -> str | None:
    mode = request.query_params.get("mode")
    if mode is not None and mode not in _MODES:
        msg = "mode must be live or replay"
        raise GatewayError("invalid_request", msg, param="mode")
    return mode


def _query_window(request: Request) -> float | None:
    raw = request.query_params.get("window_s")
    if raw is None:
        return None
    try:
        window = float(raw)
    except ValueError:
        window = -1.0
    if window <= 0:
        msg = "window_s must be a positive number of seconds"
        raise GatewayError("invalid_request", msg, param="window_s")
    return window


def _wants_all(request: Request, principal: Principal) -> bool:
    if request.query_params.get("scope") != "all":
        return False
    if SCOPE_ADMIN not in principal.scopes:
        msg = "the all-tenants view needs the admin scope"
        raise GatewayError("forbidden", msg)
    return True


@router.get("/api/traces/{request_id}")
async def get_trace(request_id: str, request: Request) -> JSONResponse:
    principal = _authenticate(request, SCOPE_TRACES)
    if isinstance(principal, JSONResponse):
        return principal
    state = request.app.state
    visible = _visible_scopes(request, principal)
    attempts = [a for a in state.ledger.attempts_for(request_id) if a.tenant_scope in visible]
    return JSONResponse(
        content={
            "request_id": request_id,
            "execution_mode": (
                inspect_request(attempts)["execution_mode"] or state.settings.execution_mode
            ),
            "policy_version": state.settings.policy_version,
            "attempts": [a.model_dump() for a in attempts],
            "inspector": inspect_request(attempts),
        }
    )


@router.get("/api/requests/recent")
async def recent_requests(request: Request) -> JSONResponse:
    principal = _authenticate(request, SCOPE_TRACES)
    if isinstance(principal, JSONResponse):
        return principal
    try:
        limit = int(request.query_params.get("limit", _RECENT_DEFAULT))
    except ValueError:
        return GatewayError(
            "invalid_request", "limit must be an integer", param="limit"
        ).to_response()
    limit = max(1, min(limit, _RECENT_MAX))
    groups: dict[str, list[AttemptRecord]] = defaultdict(list)
    for r in _rows_for(request, principal, all_tenants=False):
        groups[r.request_id].append(r)
    latest = [max(attempts, key=lambda r: r.finished) for attempts in groups.values()]
    ordered = sorted(latest, key=lambda r: r.finished, reverse=True)[:limit]
    items = [_recent_item(r, groups[r.request_id]) for r in ordered]
    return JSONResponse(content={"requests": items})


def _recent_item(last: AttemptRecord, attempts: Sequence[AttemptRecord]) -> dict[str, Any]:
    """One inspector-list row. Every fact comes from the caller's visible attempts only."""
    ordered = sorted(attempts, key=lambda a: a.started)
    return {
        "request_id": last.request_id,
        "mode": last.mode,
        "last_status": last.status,
        "finished": last.finished,
        "route": served_by(ordered),
        "n_attempts": len(ordered),
        "duration_ms": (max(a.finished for a in ordered) - ordered[0].started) * 1000.0,
    }


@router.get("/api/metrics/summary")
async def metrics_summary(request: Request) -> JSONResponse:
    principal = _authenticate(request, SCOPE_METRICS)
    if isinstance(principal, JSONResponse):
        return principal
    try:
        all_tenants = _wants_all(request, principal)
        mode = _query_mode(request)
        window = _query_window(request)
        rows = _rows_for(request, principal, all_tenants=all_tenants)
        summary: dict[str, Any] = summarize_ledger(
            rows,
            mode=mode,
            now=time.time(),
            window_s=window,
            quality_labels=getattr(request.app.state, "quality_labels", None),
        )
    except GatewayError as exc:
        return exc.to_response()
    except ValueError as exc:
        return GatewayError("invalid_request", str(exc), param="mode").to_response()
    summary["scope"] = "all_tenants" if all_tenants else "own_tenant"
    summary["stage_quantiles"] = _stage_quantiles(request, all_tenants, summary["execution_mode"])
    return JSONResponse(content=summary)


def _stage_quantiles(
    request: Request, all_tenants: bool, mode: str | None
) -> dict[str, Any] | None:
    """Telemetry is a process-wide aggregate across tenants, so only the all-tenants (admin)
    view may show it. A tenant never sees quantiles that include other tenants' traffic."""
    metrics = getattr(request.app.state, "telemetry_metrics", None)
    if not all_tenants or not isinstance(metrics, Metrics):
        return None
    try:
        snap = metrics.snapshot(mode)
    except ValueError:
        return None
    return dict(snap)


@router.get("/api/cost/report")
async def cost_report(request: Request) -> JSONResponse:
    principal = _authenticate(request, SCOPE_METRICS)
    if isinstance(principal, JSONResponse):
        return principal
    try:
        all_tenants = _wants_all(request, principal)
        mode = _query_mode(request)
    except GatewayError as exc:
        return exc.to_response()
    rows: Sequence[AttemptRecord] = _rows_for(request, principal, all_tenants=all_tenants)
    reports = cost_reports_by_mode(r for r in rows if mode is None or r.mode == mode)
    return JSONResponse(
        content={
            "reports": {m: rep.to_dict() for m, rep in reports.items()},
            "comparison": None,
            "comparison_note": (
                "Cost reduction needs a strong-only baseline ledger over the identical "
                "requests. None is attached here; scripts/self_evaluation.py computes it."
            ),
        }
    )


@router.get("/api/cache/diagnosis")
async def cache_diagnosis(request: Request) -> JSONResponse:
    """Is the prompt cache actually hitting, and if not, which byte broke it?

    Admin only, for the same reason /metrics is: it aggregates every tenant's prefixes, so
    a tenant must never read it. `?reveal=true` returns the differing text itself, which is
    withheld by default because it is prompt content.
    """
    principal = _authenticate(request, SCOPE_METRICS)
    if isinstance(principal, JSONResponse):
        return principal
    if SCOPE_ADMIN not in principal.scopes:
        return GatewayError(
            "forbidden", "the cache diagnosis spans every tenant: admin only"
        ).to_response()
    store = getattr(request.app.state, "cache_observations", None)
    rows = store.snapshot() if store is not None else []
    reveal = request.query_params.get("reveal", "").lower() == "true"
    return JSONResponse(
        content={
            "enabled": bool(store is not None and store.enabled),
            "report": cache_report(rows),
            "invalidators": [asdict(i) for i in find_invalidators(rows, reveal_text=reveal)],
            "retention": (
                "Recent system prompts are kept in a bounded in-memory ring so two prefixes "
                "can be compared. Never written to disk, never logged, and the differing "
                "text is returned only with reveal=true."
            ),
            "note": (
                "A cache read is a subset of the input tokens. An invalidator is two "
                "requests whose prefixes are identical but for a varying value, neither of "
                "which read from cache."
            ),
        }
    )


@router.get("/metrics")
async def prometheus_metrics(request: Request) -> Response:
    principal = _authenticate(request, SCOPE_METRICS)
    if isinstance(principal, JSONResponse):
        return principal
    metrics = getattr(request.app.state, "telemetry_metrics", None)
    if not isinstance(metrics, Metrics):
        return JSONResponse(
            status_code=404,
            content={"error": {"code": "invalid_request", "message": "telemetry is not enabled"}},
        )
    if SCOPE_ADMIN not in principal.scopes:
        return GatewayError(
            "forbidden", "metrics are a process-wide aggregate: admin only"
        ).to_response()
    return Response(content=metrics.exposition(), media_type="text/plain; version=0.0.4")
