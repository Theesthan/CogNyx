"""The routing policy (PRD J03): when the small model is attempted and when the strong model
is used directly. Every decision carries a REASON CODE from a fixed set, never prose invented
at runtime, plus the probability, the threshold and the artifact revision when they exist.

Order of the guards (the first that fires wins), all of which send the request STRONG:
  strong model missing, hard safety policy, small model missing, request missing,
  unverifiable task, deadline too short for two attempts, then (learned mode only) artifact
  missing, pilot artifact not enabled, features unavailable, truncated input, out of
  distribution, router error, no feasible tau, and finally p < tau.
A request reaches the small model only by passing every guard.

Two modes: `fixed` sends everything to `fixed_route` after the guards; `learned` uses the
calibrated probability against `tau`, which was fit on the calibration split alone.

The frozen `Router.decide(request, features)` has no deadline argument, so the
deadline guard needs `decide_with_context`; `decide` delegates with no deadline known and the
cascade engine enforces the same two-attempt rule itself.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from app.cascade.validators import UnsupportedConstraint, constraints_from_request
from app.router.artifacts import RouterArtifact
from app.router.features import FEATURE_NAMES, extract_features
from app.schemas import ChatCompletionRequest, Route, RouteDecision

POLICY_VERSION = "b-router-v1"
REASON_CODES = frozenset(
    {
        "strong_model_missing",
        "hard_safety_policy",
        "small_model_missing",
        "request_missing",
        "unverifiable_task",
        "deadline_too_short_for_two_attempts",
        "fixed_route_small",
        "fixed_route_strong",
        "router_artifact_missing",
        "router_pilot_not_enabled",
        "features_unavailable",
        "input_truncated",
        "out_of_distribution",
        "router_error",
        "no_feasible_tau",
        "p_below_tau",
        "p_at_or_above_tau",
    }
)


@dataclass(frozen=True)
class PolicyConfig:
    mode: Literal["fixed", "learned"] = "learned"
    fixed_route: Route = "strong"
    min_two_attempt_s: float = 45.0
    ood_max_violations: int = 2
    allow_pilot_artifact: bool = False
    small_available: bool = True
    strong_available: bool = True


def _default_verifiable(request: ChatCompletionRequest) -> bool:
    try:
        return constraints_from_request(request).licenses_acceptance
    except UnsupportedConstraint:
        return False


class RoutingPolicy:
    def __init__(
        self,
        config: PolicyConfig,
        artifact: RouterArtifact | None = None,
        is_verifiable: Callable[[ChatCompletionRequest], bool] = _default_verifiable,
        safety_policy: Callable[[ChatCompletionRequest], bool] | None = None,
    ) -> None:
        self._cfg, self._artifact = config, artifact
        self._verifiable, self._safety = is_verifiable, safety_policy

    async def decide(
        self, request: ChatCompletionRequest | None, features: dict[str, float] | None
    ) -> RouteDecision:
        return self.decide_with_context(request, features)

    def decide_with_context(
        self,
        request: ChatCompletionRequest | None,
        features: Mapping[str, float] | None,
        *,
        deadline_remaining_s: float | None = None,
    ) -> RouteDecision:
        reason = self._guard(request, deadline_remaining_s)
        if reason is not None:
            return self._strong(reason)
        if self._cfg.mode == "fixed":
            return RouteDecision(
                route=self._cfg.fixed_route,
                policy_version=POLICY_VERSION,
                reason=f"fixed_route_{self._cfg.fixed_route}",
            )
        try:
            return self._learned(request, features)
        except Exception:  # noqa: BLE001 - a router failure must degrade to strong, never raise
            return self._strong("router_error")

    # --- guards ----------------------------------------------------------------

    def _guard(self, request: ChatCompletionRequest | None, remaining: float | None) -> str | None:
        if not self._cfg.strong_available:
            return "strong_model_missing"
        if request is not None and self._safety is not None and self._safety(request):
            return "hard_safety_policy"
        if not self._cfg.small_available:
            return "small_model_missing"
        if request is None:
            return "request_missing"
        if not self._verifiable(request):
            return "unverifiable_task"
        if remaining is not None and remaining < self._cfg.min_two_attempt_s:
            return "deadline_too_short_for_two_attempts"
        return None

    # --- learned mode ----------------------------------------------------------

    def _vector(
        self,
        request: ChatCompletionRequest | None,
        features: Mapping[str, float] | None,
        art: RouterArtifact,
    ) -> tuple[list[float] | None, str | None]:
        if features is not None:
            if any(name not in features for name in FEATURE_NAMES):
                return None, "features_unavailable"
            return [float(features[name]) for name in FEATURE_NAMES], None
        assert request is not None
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        result = extract_features(messages, art.vocab)
        if result.empty:
            return None, "features_unavailable"
        if result.truncated:
            return None, "input_truncated"
        return list(result.values), None

    def _learned(
        self, request: ChatCompletionRequest | None, features: Mapping[str, float] | None
    ) -> RouteDecision:
        art = self._artifact
        if art is None:
            return self._strong("router_artifact_missing")
        if art.status == "pilot" and not self._cfg.allow_pilot_artifact:
            return self._strong("router_pilot_not_enabled")
        vector, problem = self._vector(request, features, art)
        if vector is None:
            return self._strong(problem or "features_unavailable")
        if art.envelope.violations(vector) > self._cfg.ood_max_violations:
            return self._strong("out_of_distribution")
        revision = art.sha256[:16]
        if math.isinf(art.tau):
            return self._strong("no_feasible_tau", revision=revision)
        p = art.predict(vector)
        route: Route = "small" if p >= art.tau else "strong"
        return RouteDecision(
            route=route,
            p_small_success=p,
            threshold=art.tau,
            policy_version=POLICY_VERSION,
            model_revision=revision,
            reason="p_at_or_above_tau" if route == "small" else "p_below_tau",
        )

    @staticmethod
    def _strong(reason: str, revision: str | None = None) -> RouteDecision:
        return RouteDecision(
            route="strong", policy_version=POLICY_VERSION, model_revision=revision, reason=reason
        )
