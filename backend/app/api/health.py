"""Health endpoints. Readiness states the execution mode so nothing can mistake
a replay run for a live one."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health/live")
async def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
async def ready(request: Request) -> dict[str, object]:
    settings = request.app.state.settings
    provider_health = await request.app.state.strong_provider.health()
    return {
        "status": "ok" if provider_health.ok else "degraded",
        "execution_mode": settings.execution_mode,
        "small_model": settings.small_model,
        "strong_model": settings.strong_model,
        "policy_version": settings.policy_version,
        "provider": provider_health.detail,
    }
