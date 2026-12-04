"""J04 engine: buffered draft, hard validators, judge, escalation, final re-validation.

Every provider here is an in-process fake: no tokens are spent.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable

import pytest

from app.cascade import Cascade
from app.cascade import judge as J
from app.cascade import validators as V
from app.cascade.engine import CascadeConfig, CascadeError, VerifiedCascade, VerifiedOutcome
from app.providers.base import CompletionResult, Deadline, ProviderError, ProviderRequest
from app.schemas import ChatCompletionRequest, ChatMessage, JsonSchemaFormat, RouteDecision

SMALL, STRONG = "small-m", "strong-m"
GOOD = '{"name": "A", "age": 1}'
Item = CompletionResult | Exception | Callable[[], Awaitable[CompletionResult]]


def res(text: str, model: str, finish: str = "stop", cost: float = 0.01) -> CompletionResult:
    return CompletionResult(
        model_id=model,
        model_revision="r",
        text=text,
        finish_reason=finish,  # type: ignore[arg-type]
        input_tokens=10,
        output_tokens=5,
        harness_overhead_tokens=19_000,
        cost_usd=cost,
        usage_source="provider",
        execution_mode="live",
    )


class Fake:
    name = "fake"

    def __init__(self, script: list[Item]) -> None:
        self.script = list(script)
        self.calls: list[tuple[ProviderRequest, Deadline]] = []

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        self.calls.append((request, deadline))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, CompletionResult):
            return item
        return await item()

    def stream(self, request: ProviderRequest, deadline: Deadline):  # type: ignore[no-untyped-def]
        raise AssertionError("the cascade must never stream: nothing unverified may be emitted")

    async def health(self):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        return None


def request(
    fmt: JsonSchemaFormat | None = JsonSchemaFormat(type="json_object"),
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto", messages=[ChatMessage(role="user", content="hi")], response_format=fmt
    )


PREQ = ProviderRequest(
    model_id="alias",
    model_revision="r",
    messages=[{"role": "user", "content": "hi"}],
    temperature=0.0,
    top_p=1.0,
    max_output_tokens=256,
    stop=None,
    response_format=None,
)
SMALL_DEC = RouteDecision(route="small", policy_version="t", reason="p_at_or_above_tau")
STRONG_DEC = RouteDecision(route="strong", policy_version="t", reason="p_below_tau")


def make(
    small: Fake | None, strong: Fake, judge: J.Judge | None = None, **cfg: object
) -> VerifiedCascade:
    config = CascadeConfig(
        small_model_id=SMALL,
        strong_model_id=STRONG,
        min_two_attempt_s=0.0,
        retry_backoff_s=0.0,
        **cfg,
    )  # type: ignore[arg-type]
    return VerifiedCascade(
        small=small, strong=strong, judge=judge or J.DeterministicJudge(), config=config
    )


async def run(
    engine: VerifiedCascade,
    dec: RouteDecision = SMALL_DEC,
    secs: float = 60.0,
    req: ChatCompletionRequest | None = None,
) -> VerifiedOutcome:
    out = await engine.run(req or request(), PREQ, dec, Deadline.after(secs))
    assert isinstance(out, VerifiedOutcome)
    return out


def test_engine_satisfies_the_frozen_cascade_protocol() -> None:
    assert isinstance(make(Fake([]), Fake([])), Cascade)


# --- accept ------------------------------------------------------------------


async def test_a_verified_small_draft_is_accepted_and_strong_is_never_called() -> None:
    small, strong = Fake([res(GOOD, SMALL)]), Fake([])
    out = await run(make(small, strong))
    assert out.result.model_id == SMALL
    assert out.accepted_from == "small_draft"
    assert out.judge_reason == "hard_validators_passed"
    assert len(out.attempts) == 1
    assert out.attempt_roles == ("small_draft",)
    assert out.attempt_statuses == ("ok",)
    assert strong.calls == []


async def test_each_provider_is_asked_for_its_own_model() -> None:
    small, strong = Fake([res("not json", SMALL)]), Fake([res(GOOD, STRONG)])
    await run(make(small, strong))
    assert small.calls[0][0].model_id == SMALL
    assert strong.calls[0][0].model_id == STRONG


# --- escalate ----------------------------------------------------------------


async def test_a_failed_draft_is_discarded_and_the_strong_answer_is_served() -> None:
    draft = res("sure! here is some prose, not JSON", SMALL, cost=0.004)
    final = res(GOOD, STRONG, cost=0.098)
    out = await run(make(Fake([draft]), Fake([final])))
    assert out.result is final
    assert out.accepted_from == "strong_escalated"
    assert out.judge_reason == "hard_validation_failed"
    # The discarded draft still cost tokens, so it is in the attempts the ledger will see.
    assert out.attempts == (draft, final)
    assert out.attempt_roles == ("small_draft", "strong_escalated")
    assert out.attempt_statuses == ("rejected", "ok")
    assert out.attempts[0].cost_usd == 0.004
    assert out.attempts[0].harness_overhead_tokens == 19_000


async def test_an_abstaining_judge_escalates_unverifiable_work() -> None:
    out = await run(
        make(Fake([res("a fine free-form answer", SMALL)]), Fake([res("strong answer", STRONG)])),
        req=request(None),
    )
    assert out.accepted_from == "strong_escalated"
    assert out.judge_reason == "no_structural_validator"


async def test_a_judge_timeout_escalates() -> None:
    class Slow:
        async def judge(self, inp: J.JudgeInput) -> J.JudgeVerdict:
            await asyncio.sleep(5)
            return J.JudgeVerdict("accept", "x")

    out = await run(
        make(Fake([res(GOOD, SMALL)]), Fake([res(GOOD, STRONG)]), Slow(), judge_timeout_s=0.05)
    )
    assert out.accepted_from == "strong_escalated"
    assert out.judge_reason == "judge_timeout"


async def test_a_crashing_judge_escalates() -> None:
    class Boom:
        async def judge(self, inp: J.JudgeInput) -> J.JudgeVerdict:
            raise RuntimeError("judge exploded")

    out = await run(make(Fake([res(GOOD, SMALL)]), Fake([res(GOOD, STRONG)]), Boom()))
    assert (out.accepted_from, out.judge_reason) == ("strong_escalated", "judge_error")


async def test_a_judge_cannot_bless_a_draft_the_validators_rejected() -> None:
    class Rogue:
        async def judge(self, inp: J.JudgeInput) -> J.JudgeVerdict:
            return J.JudgeVerdict("accept", "trust_me")

    out = await run(make(Fake([res("not json", SMALL)]), Fake([res(GOOD, STRONG)]), Rogue()))
    assert out.accepted_from == "strong_escalated"
    assert out.judge_reason == "hard_validation_failed"


async def test_a_truncated_draft_is_never_accepted_even_if_it_validates() -> None:
    out = await run(make(Fake([res(GOOD, SMALL, finish="length")]), Fake([res(GOOD, STRONG)])))
    assert (out.accepted_from, out.judge_reason) == ("strong_escalated", "draft_truncated")


async def test_a_small_provider_failure_escalates_after_a_bounded_retry() -> None:
    small = Fake([ProviderError("cli died"), ProviderError("cli died again")])
    out = await run(make(small, Fake([res(GOOD, STRONG)])))
    assert out.accepted_from == "strong_escalated"
    assert out.judge_reason == "small_attempt_failed"
    assert len(small.calls) == 2  # one try plus one transport retry, no more
    assert [f.status for f in out.failures] == ["error", "error"]
    assert [f.role for f in out.failures] == ["small_draft", "small_draft"]


# --- no valid response: explicit error, never the discarded draft ------------


async def test_a_rejected_draft_is_not_served_when_strong_then_fails() -> None:
    draft = res("DRAFT-NOT-JSON", SMALL)
    engine = make(Fake([draft]), Fake([ProviderError("strong down"), ProviderError("still down")]))
    with pytest.raises(CascadeError) as caught:
        await run(engine)
    err = caught.value
    assert err.code == "no_valid_response"
    assert err.attempts == (draft,)  # the ledger still sees the spend
    assert "DRAFT-NOT-JSON" not in str(err)
    assert len(err.failures) == 2


async def test_strong_failure_without_a_draft_is_a_provider_error() -> None:
    with pytest.raises(CascadeError) as caught:
        await run(make(None, Fake([ProviderError("down"), ProviderError("down")])), STRONG_DEC)
    assert caught.value.code == "provider_error"
    assert caught.value.attempts == ()


async def test_a_strong_response_that_fails_validation_is_a_typed_error() -> None:
    final = res("still not json", STRONG)
    with pytest.raises(CascadeError) as caught:
        await run(make(None, Fake([final])), STRONG_DEC)
    assert caught.value.code == "validation_failed"
    assert caught.value.attempts == (final,)


async def test_validation_runs_again_on_the_escalated_strong_output() -> None:
    draft, final = res("bad", SMALL), res("also bad", STRONG)
    with pytest.raises(CascadeError) as caught:
        await run(make(Fake([draft]), Fake([final])))
    assert caught.value.code == "validation_failed"
    assert caught.value.attempts == (draft, final)  # both attempts reach the ledger


async def test_unsupported_constraints_fail_before_any_provider_spend() -> None:
    bad = JsonSchemaFormat(type="json_schema", json_schema={"schema": {"$ref": "https://x/y"}})
    small, strong = Fake([]), Fake([])
    with pytest.raises(CascadeError) as caught:
        await run(make(small, strong), req=request(bad))
    assert caught.value.code == "unsupported_parameter"
    assert small.calls == strong.calls == []


# --- direct strong, deadlines, retries ---------------------------------------


async def test_a_direct_strong_route_never_calls_the_small_model() -> None:
    small, strong = Fake([]), Fake([res(GOOD, STRONG)])
    out = await run(make(small, strong), STRONG_DEC)
    assert out.accepted_from == "strong_direct"
    assert out.attempt_roles == ("strong_direct",)
    assert small.calls == []


async def test_a_missing_small_model_goes_straight_to_strong() -> None:
    out = await run(make(None, Fake([res(GOOD, STRONG)])))
    assert (out.accepted_from, out.judge_reason) == ("strong_direct", "small_model_missing")


async def test_too_little_time_for_two_attempts_goes_straight_to_strong() -> None:
    engine = VerifiedCascade(
        small=Fake([]),
        strong=Fake([res(GOOD, STRONG)]),
        judge=J.DeterministicJudge(),
        config=CascadeConfig(small_model_id=SMALL, strong_model_id=STRONG, min_two_attempt_s=45.0),
    )
    out = await run(engine, secs=10.0)
    assert (out.accepted_from, out.judge_reason) == (
        "strong_direct",
        "deadline_too_short_for_two_attempts",
    )


async def test_the_small_attempt_gets_only_a_share_of_the_deadline() -> None:
    small = Fake([res(GOOD, SMALL)])
    await run(make(small, Fake([])), secs=60.0)
    assert small.calls[0][1].remaining() <= 30.5  # default fraction 0.5 leaves time for strong


async def test_a_transient_strong_failure_is_retried_once_and_both_tries_are_recorded() -> None:
    strong = Fake([ProviderError("blip"), res(GOOD, STRONG)])
    out = await run(make(None, strong), STRONG_DEC)
    assert out.accepted_from == "strong_direct"
    assert len(strong.calls) == 2
    assert [f.status for f in out.failures] == ["error"]


async def test_no_retry_is_attempted_when_the_deadline_cannot_afford_one() -> None:
    strong = Fake([ProviderError("blip"), res(GOOD, STRONG)])
    engine = make(None, strong, min_retry_budget_s=100.0)
    with pytest.raises(CascadeError) as caught:
        await run(engine, STRONG_DEC, secs=5.0)
    assert len(strong.calls) == 1
    assert caught.value.code == "provider_error"


async def test_a_hung_provider_ends_in_deadline_exceeded() -> None:
    async def hang() -> CompletionResult:
        await asyncio.sleep(10)
        return res(GOOD, STRONG)

    with pytest.raises(CascadeError) as caught:
        await run(make(None, Fake([hang])), STRONG_DEC, secs=0.1)
    assert caught.value.code == "deadline_exceeded"
    assert [f.status for f in caught.value.failures] == ["timeout"]


async def test_the_engine_never_streams_a_draft() -> None:
    # Fake.stream raises AssertionError if touched; a full accept-and-escalate run must not.
    await run(make(Fake([res("bad", SMALL)]), Fake([res(GOOD, STRONG)])))


def test_outcome_is_a_subclass_of_the_frozen_cascade_outcome() -> None:
    from app.cascade import CascadeOutcome

    assert issubclass(VerifiedOutcome, CascadeOutcome)
    assert dataclasses.is_dataclass(VerifiedOutcome)


def test_constraint_resolver_can_be_replaced() -> None:
    engine = VerifiedCascade(
        small=Fake([]),
        strong=Fake([]),
        judge=J.DeterministicJudge(),
        config=CascadeConfig(small_model_id=SMALL, strong_model_id=STRONG),
        constraints_resolver=lambda _r: V.Constraints(python_syntax=True),
    )
    assert engine is not None
