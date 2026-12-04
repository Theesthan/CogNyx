"""Operator endpoints. Tenant-scoped, no prompt text by default.

U0 ships the trace read so every slice can prove its attempts reached the ledger.
Track C owns this file from here and adds the metrics summary and the cost report.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.api.chat import authorize

router = APIRouter()


@router.get("/api/traces/{request_id}")
async def get_trace(request_id: str, request: Request) -> JSONResponse:
    scope = authorize(request)
    if isinstance(scope, JSONResponse):
        return scope
    state = request.app.state
    attempts = [a for a in state.ledger.attempts_for(request_id) if a.tenant_scope == scope]
    return JSONResponse(
        content={
            "request_id": request_id,
            "execution_mode": state.settings.execution_mode,
            "policy_version": state.settings.policy_version,
            "attempts": [a.model_dump() for a in attempts],
        }
    )
