"""A ProviderAdapter facade over the real VerifiedCascade, for the evaluation's third arm.

The evaluation compares three arms over identical items: strong-only (the baseline),
small-only, and CogNyx itself. This module is how the third arm stays honest. It drives
`app.cascade.VerifiedCascade` and `app.router.RoutingPolicy` directly, so the measurement is
of the shipped engine and not of a reimplementation that could quietly disagree with it.

Cost: the returned CompletionResult carries the SUM over EVERY attempt the cascade made,
the rejected draft included. A draft that was paid for and then discarded is still spend
(.claude/rules/cost-accounting.md), and reporting only the escalation would make the cascade
look cheaper than it is. If any attempt's cost is unknown the total is None, never a smaller
number: an unknown cost is never silently zero.

What this arm can accept is bounded by the deterministic layer, by design. The judge
abstains when no structural validator licenses acceptance (PRD J04), so a free-text answer
escalates however good it is. That is the point of "never return an unverified draft", and
it is also why the achievable saving on a mostly free-text task mix is small. The number
that comes out of here is a measurement of that policy, not a defect in it.
"""

from __future__ import annotations

from app.cascade import CascadeOutcome
from app.cascade.engine import CascadeConfig, CascadeError, VerifiedCascade
from app.cascade.judge import DeterministicJudge
from app.config import MODEL_ALIAS
from app.providers.base import (
    CompletionResult,
    Deadline,
    ProviderAdapter,
    ProviderError,
    ProviderRequest,
    Timings,
)
from app.router.policy import PolicyConfig, RoutingPolicy
from app.schemas import ChatCompletionRequest


def _as_chat_request(request: ProviderRequest) -> ChatCompletionRequest:
    """Rebuild the client-level request the cascade needs for constraint resolution.

    The eval speaks ProviderRequest; the cascade resolves its hard constraints from the
    client request's response_format, so the two must agree or the arm would be verified
    against constraints the real gateway never saw.
    """
    return ChatCompletionRequest.model_validate(
        {
            "model": MODEL_ALIAS,
            "messages": [dict(m) for m in request.messages],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_completion_tokens": request.max_output_tokens,
            "response_format": request.response_format,
        }
    )


def _summed(outcome: CascadeOutcome, served: CompletionResult) -> CompletionResult:
    """The served text, billed for every attempt that was made to get it."""
    attempts = tuple(outcome.attempts) or (served,)
    costs = [a.cost_usd for a in attempts]
    total_cost = None if any(c is None for c in costs) else sum(c for c in costs if c is not None)
    ins = [a.input_tokens for a in attempts]
    outs = [a.output_tokens for a in attempts]
    return CompletionResult(
        model_id=served.model_id,
        model_revision=served.model_revision,
        text=served.text,
        finish_reason=served.finish_reason,
        input_tokens=None if any(t is None for t in ins) else sum(t or 0 for t in ins),
        output_tokens=None if any(t is None for t in outs) else sum(t or 0 for t in outs),
        harness_overhead_tokens=sum(a.harness_overhead_tokens for a in attempts),
        cost_usd=total_cost,
        usage_source=served.usage_source,
        execution_mode=served.execution_mode,
        timings=Timings(
            provider_ms=sum(a.timings.provider_ms or 0.0 for a in attempts),
            total_ms=sum(a.timings.total_ms or 0.0 for a in attempts),
        ),
    )


class CascadeArm:
    """Adapts the cascade to the ProviderAdapter shape the eval runner already speaks."""

    def __init__(self, cascade: VerifiedCascade, router: RoutingPolicy) -> None:
        self._cascade, self._router = cascade, router
        self.accepted_small = 0  # drafted, verified, served
        self.escalated = 0  # drafted, REJECTED, then the strong model (the draft was paid for)
        self.strong_direct = 0  # never drafted: the router refused an unverifiable task
        # Every attempt, with the model that made it. A summed row cannot be priced: its
        # tokens span two models at different rates. The as-metered column cannot compare
        # arms either, because the disk cache reports 0.0 for a call already paid for once.
        # The modeled column is computed from these rows.
        self.attempts: list[dict[str, object]] = []

    def _record(self, outcome: CascadeOutcome, request_key: str) -> None:
        roles = getattr(outcome, "attempt_roles", ()) or ()
        for i, attempt in enumerate(outcome.attempts):
            self.attempts.append(
                {
                    "request_key": request_key,
                    "role": roles[i] if i < len(roles) else "strong_direct",
                    "model_id": attempt.model_id,
                    "input_tokens": attempt.input_tokens,
                    "output_tokens": attempt.output_tokens,
                    "harness_overhead_tokens": attempt.harness_overhead_tokens,
                    "cost_usd_as_metered": attempt.cost_usd,
                    "usage_source": attempt.usage_source,
                }
            )

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        chat = _as_chat_request(request)
        decision = self._router.decide_with_context(
            chat, None, deadline_remaining_s=deadline.remaining()
        )
        try:
            outcome = await self._cascade.run(chat, request, decision, deadline)
        except CascadeError as exc:
            # No valid response is a typed failure, never a best-effort answer.
            raise ProviderError(f"cascade produced no valid response: {exc}") from exc
        self._record(outcome, request.cache_key())
        if outcome.accepted_from == "small_draft":
            self.accepted_small += 1
        elif any(r == "small_draft" for r in getattr(outcome, "attempt_roles", ()) or ()):
            # A draft was made and thrown away: that is an escalation, and it cost tokens.
            self.escalated += 1
        else:
            # No draft was ever attempted, so no draft was wasted. Calling this an
            # escalation would claim spend that never happened.
            self.strong_direct += 1
        return _summed(outcome, outcome.result)

    async def stream(self, request: ProviderRequest, deadline: Deadline):  # type: ignore[no-untyped-def]
        msg = "the eval arm does not stream"
        raise NotImplementedError(msg)

    async def health(self):  # type: ignore[no-untyped-def]
        msg = "the eval arm has no health endpoint"
        raise NotImplementedError(msg)

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        return None


def build_cascade_arm(
    small: ProviderAdapter,
    strong: ProviderAdapter,
    small_model_id: str,
    strong_model_id: str,
) -> CascadeArm:
    """The conservative P0 configuration (CLAUDE.md section 2, PRD section 8).

    The route is FIXED to small rather than learned: no trained router exists, and a
    hard-coded "learned" decision would be a fabricated number. Every draft still has to
    pass the deterministic validators and the judge before it can be served, so fixing the
    route widens what is attempted, never what is accepted.
    """
    router = RoutingPolicy(PolicyConfig(mode="fixed", fixed_route="small"))
    cascade = VerifiedCascade(
        small=small,
        strong=strong,
        judge=DeterministicJudge(),
        config=CascadeConfig(
            small_model_id=small_model_id,
            strong_model_id=strong_model_id,
        ),
    )
    return CascadeArm(cascade, router)
