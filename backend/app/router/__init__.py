"""Router seam (U0 frozen). Track B implements features, LightGBM and calibration."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.schemas import ChatCompletionRequest, RouteDecision


@runtime_checkable
class Router(Protocol):
    async def decide(
        self, request: ChatCompletionRequest | None, features: dict[str, float] | None
    ) -> RouteDecision: ...


class DirectStrongRouter:
    """The U0 default and the permanent fallback: when the router is missing, unsure,
    out of distribution or too slow, the request goes straight to the strong model."""

    policy_version = "u0-direct-strong"

    async def decide(
        self, request: ChatCompletionRequest | None, features: dict[str, float] | None
    ) -> RouteDecision:
        return RouteDecision(
            route="strong",
            p_small_success=None,
            threshold=None,
            policy_version=self.policy_version,
            reason="router_not_configured",
        )
