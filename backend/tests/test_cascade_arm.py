"""The eval's cascade arm: a ProviderAdapter facade over the REAL VerifiedCascade.

The point of the facade is that the evaluation measures the shipped engine rather than a
reimplementation of it, and that the cost it reports is the cost of the WHOLE cascade:
a draft that was paid for and then rejected is still spend.
"""

from __future__ import annotations

import pytest

from app.providers.base import CompletionResult, Deadline, ProviderRequest, Timings
from app_eval.cascade_arm import build_cascade_arm

pytestmark = pytest.mark.asyncio


def completion(
    text: str, model: str, cost: float | None, tokens: tuple[int, int]
) -> CompletionResult:
    return CompletionResult(
        model_id=model,
        model_revision="rev",
        text=text,
        finish_reason="stop",
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        harness_overhead_tokens=100,
        cost_usd=cost,
        usage_source="provider",
        execution_mode="live",
        timings=Timings(),
    )


class Stub:
    def __init__(self, result: CompletionResult) -> None:
        self.result, self.calls = result, 0

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        self.calls += 1
        return self.result

    async def stream(self, request: ProviderRequest, deadline: Deadline):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    async def health(self):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        return None


def json_request() -> ProviderRequest:
    return ProviderRequest(
        model_id="cognyx-auto",
        model_revision="rev",
        messages=[{"role": "user", "content": "Extract name. Reply as JSON."}],
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=256,
        stop=None,
        response_format={"type": "json_object"},
    )


async def test_an_accepted_draft_serves_the_small_answer_and_bills_only_it() -> None:
    small = Stub(completion('{"name": "Ada"}', "small", 0.001, (10, 5)))
    strong = Stub(completion('{"name": "WRONG"}', "strong", 0.10, (10, 5)))
    arm = build_cascade_arm(small, strong, "small", "strong")
    out = await arm.generate(json_request(), Deadline.after(300))
    assert out.text == '{"name": "Ada"}'
    assert strong.calls == 0, "an accepted draft must not also pay for the strong model"
    assert out.cost_usd == pytest.approx(0.001)


async def test_a_rejected_draft_is_still_billed_on_top_of_the_escalation() -> None:
    """The draft was paid for and discarded. Reporting only the strong cost would make the
    cascade look cheaper than it is (.claude/rules/cost-accounting.md)."""
    small = Stub(completion("not json at all", "small", 0.001, (10, 5)))
    strong = Stub(completion('{"name": "Ada"}', "strong", 0.10, (10, 7)))
    arm = build_cascade_arm(small, strong, "small", "strong")
    out = await arm.generate(json_request(), Deadline.after(300))
    assert out.text == '{"name": "Ada"}', "the rejected draft is never served"
    assert small.calls == 1 and strong.calls == 1
    assert out.cost_usd == pytest.approx(0.101), "draft + escalation, not just the escalation"
    assert out.output_tokens == 12, "tokens are summed over every attempt too"


async def test_an_unknown_attempt_cost_makes_the_total_unknown_not_smaller() -> None:
    small = Stub(completion("not json at all", "small", None, (10, 5)))
    strong = Stub(completion('{"name": "Ada"}', "strong", 0.10, (10, 7)))
    arm = build_cascade_arm(small, strong, "small", "strong")
    out = await arm.generate(json_request(), Deadline.after(300))
    assert out.cost_usd is None, "an unknown cost is never silently dropped to zero"


async def test_every_attempt_is_recorded_with_its_own_model_for_modeled_pricing() -> None:
    """A summed row cannot be priced: its tokens span two models at different rates, and the
    disk cache reports 0.0 for an already-paid call, so the as-metered column cannot compare
    arms either. The arm therefore records each attempt with the model that made it."""
    small = Stub(completion("not json", "small", None, (10, 5)))
    strong = Stub(completion('{"name": "Ada"}', "strong", 0.10, (11, 7)))
    arm = build_cascade_arm(small, strong, "small", "strong")
    await arm.generate(json_request(), Deadline.after(300))

    assert len(arm.attempts) == 2, arm.attempts
    first, second = arm.attempts
    assert first["model_id"] == "small" and first["role"] == "small_draft"
    assert second["model_id"] == "strong" and second["role"].startswith("strong")
    assert (first["input_tokens"], first["output_tokens"]) == (10, 5)
    assert (second["input_tokens"], second["output_tokens"]) == (11, 7)
    assert second["harness_overhead_tokens"] == 100


async def test_an_accepted_draft_records_one_attempt_only() -> None:
    small = Stub(completion('{"name": "Ada"}', "small", 0.001, (10, 5)))
    strong = Stub(completion("unused", "strong", 0.10, (10, 5)))
    arm = build_cascade_arm(small, strong, "small", "strong")
    await arm.generate(json_request(), Deadline.after(300))
    assert [a["model_id"] for a in arm.attempts] == ["small"]


async def test_an_unverifiable_task_goes_direct_and_is_not_called_an_escalation() -> None:
    """The router refuses to draft a task no validator can check (`unverifiable_task`), so
    no draft token is spent on it. Counting that as an escalation would claim the cascade
    paid for a draft and threw it away, which is the opposite of what happened."""
    small = Stub(completion("ignored", "small", 0.001, (10, 5)))
    strong = Stub(completion("Paris.", "strong", 0.10, (10, 5)))
    arm = build_cascade_arm(small, strong, "small", "strong")
    free_text = ProviderRequest(
        model_id="cognyx-auto",
        model_revision="rev",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=64,
        stop=None,
        response_format=None,
    )
    await arm.generate(free_text, Deadline.after(300))
    assert small.calls == 0, "an unverifiable task must not pay for a doomed draft"
    assert arm.accepted_small == 0
    assert arm.strong_direct == 1
    assert arm.escalated == 0, "nothing was drafted, so nothing was escalated"


async def test_a_rejected_draft_is_counted_as_an_escalation() -> None:
    small = Stub(completion("not json", "small", 0.001, (10, 5)))
    strong = Stub(completion('{"name": "Ada"}', "strong", 0.10, (10, 5)))
    arm = build_cascade_arm(small, strong, "small", "strong")
    await arm.generate(json_request(), Deadline.after(300))
    assert (arm.accepted_small, arm.escalated, arm.strong_direct) == (0, 1, 0)
