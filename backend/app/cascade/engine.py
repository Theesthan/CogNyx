"""The buffered, verified cascade (PRD section 4 and J04).

Guarantees, each pinned by a test:

- The small model's draft is BUFFERED in full. The engine only ever calls `generate`, never
  `stream`, so nothing unverified can be emitted.
- The hard validators run on the draft, then the judge. Accepted means both agreed; anything
  else (reject, abstain, judge timeout, judge crash, truncated draft, unsupported check)
  discards the draft and escalates to the strong model.
- A rejected draft is NEVER served, not even when the strong model then fails. With no valid
  response the outcome is an explicit `CascadeError`, which still carries every attempt so the
  ledger sees the spend of drafts that were thrown away.
- The hard validators run AGAIN on the final output whichever model produced it. A strong
  response that fails them is a typed `validation_failed`, not a non-compliant success.
- At most one small attempt and one strong attempt, plus a bounded number of transport
  retries per attempt, taken only before any response exists and only while the deadline can
  afford them. Every failed try is recorded: a retry can double-spend.

The judge here is deterministic validation plus abstention (see judge.py). It is not an oracle
of factual truth, so "accepted" means "complied with the requested hard constraints".
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from app.cascade import CascadeOutcome
from app.cascade.judge import Judge, JudgeInput, JudgeVerdict
from app.cascade.validators import (
    Constraints,
    UnsupportedConstraint,
    ValidationReport,
    constraints_from_request,
    validate,
)
from app.providers.base import (
    CompletionResult,
    Deadline,
    ProviderAdapter,
    ProviderError,
    ProviderRequest,
)
from app.providers.replay import ReplayMissError
from app.schemas import (
    AttemptRole,
    AttemptStatus,
    ChatCompletionRequest,
    ErrorCode,
    RouteDecision,
)

ConstraintsResolver = Callable[[ChatCompletionRequest], Constraints]
Sleep = Callable[[float], Awaitable[None]]
_USABLE_FINISH = frozenset({"stop", "length"})
_REPLAY_MISS = "ReplayMissError"


@dataclass(frozen=True)
class CascadeConfig:
    small_model_id: str
    strong_model_id: str
    min_two_attempt_s: float = 45.0  # below this, skip the draft: two attempts cannot fit
    small_budget_fraction: float = 0.5  # the draft may use at most this share of the deadline
    transport_retries: int = 1
    retry_backoff_s: float = 0.25
    min_retry_budget_s: float = 5.0  # do not retry unless this much deadline is left
    judge_timeout_s: float = 10.0


@dataclass(frozen=True)
class AttemptFailure:
    """A try that produced no CompletionResult (error or timeout). It may still have cost
    tokens, and its cost is unknown, so it is recorded rather than dropped."""

    role: AttemptRole
    model_id: str
    status: AttemptStatus
    error: str
    started: float
    finished: float


@dataclass(frozen=True)
class VerifiedOutcome(CascadeOutcome):
    """The frozen outcome plus what the ledger needs: a role, status and timing per attempt."""

    attempt_roles: tuple[AttemptRole, ...] = ()
    attempt_statuses: tuple[AttemptStatus, ...] = ()
    attempt_started: tuple[float, ...] = ()
    attempt_finished: tuple[float, ...] = ()
    failures: tuple[AttemptFailure, ...] = ()


class CascadeError(Exception):
    """No valid response. Carries every attempt so spend on discarded drafts is not lost."""

    def __init__(self, code: ErrorCode, message: str, trace: _Trace | None = None) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message
        t = trace or _Trace()
        self.attempts = tuple(t.results)
        self.attempt_roles = tuple(t.roles)
        self.attempt_statuses = tuple(t.statuses)
        self.failures = tuple(t.failures)


@dataclass
class _Trace:
    results: list[CompletionResult] = field(default_factory=list)
    roles: list[AttemptRole] = field(default_factory=list)
    statuses: list[AttemptStatus] = field(default_factory=list)
    started: list[float] = field(default_factory=list)
    finished: list[float] = field(default_factory=list)
    failures: list[AttemptFailure] = field(default_factory=list)

    def add(self, result: CompletionResult, role: AttemptRole, t0: float, t1: float) -> int:
        self.results.append(result)
        self.roles.append(role)
        self.statuses.append("ok")
        self.started.append(t0)
        self.finished.append(t1)
        return len(self.results) - 1

    def outcome(self, index: int, reason: str) -> VerifiedOutcome:
        return VerifiedOutcome(
            result=self.results[index],
            attempts=tuple(self.results),
            accepted_from=self.roles[index],
            judge_reason=reason,
            attempt_roles=tuple(self.roles),
            attempt_statuses=tuple(self.statuses),
            attempt_started=tuple(self.started),
            attempt_finished=tuple(self.finished),
            failures=tuple(self.failures),
        )


class VerifiedCascade:
    def __init__(
        self,
        small: ProviderAdapter | None,
        strong: ProviderAdapter,
        judge: Judge,
        config: CascadeConfig,
        constraints_resolver: ConstraintsResolver = constraints_from_request,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._small, self._strong, self._judge = small, strong, judge
        self._cfg, self._resolve, self._sleep = config, constraints_resolver, sleep

    async def run(
        self,
        request: ChatCompletionRequest,
        provider_request: ProviderRequest,
        decision: RouteDecision,
        deadline: Deadline,
    ) -> CascadeOutcome:
        try:
            constraints = self._resolve(request)
            constraints.assert_supported()
        except UnsupportedConstraint as exc:
            raise CascadeError("unsupported_parameter", f"unsupported constraint: {exc}") from exc

        trace = _Trace()
        direct_reason = self._direct_reason(decision, deadline)
        rejected_draft = False
        escalation_reason = direct_reason
        if direct_reason is None:
            draft_ok, escalation_reason = await self._try_small(
                provider_request, constraints, deadline, trace
            )
            if draft_ok:
                return trace.outcome(len(trace.results) - 1, escalation_reason)
            rejected_draft = bool(trace.results)
        role: AttemptRole = "strong_escalated" if direct_reason is None else "strong_direct"
        return await self._run_strong(
            provider_request,
            constraints,
            deadline,
            trace,
            role,
            escalation_reason or decision.reason,
            rejected_draft,
        )

    # --- routing guards --------------------------------------------------------

    def _direct_reason(self, decision: RouteDecision, deadline: Deadline) -> str | None:
        if decision.route != "small":
            return decision.reason
        if self._small is None:
            return "small_model_missing"
        if deadline.remaining() < self._cfg.min_two_attempt_s:
            return "deadline_too_short_for_two_attempts"
        return None

    # --- the small draft -------------------------------------------------------

    async def _try_small(
        self, preq: ProviderRequest, constraints: Constraints, deadline: Deadline, trace: _Trace
    ) -> tuple[bool, str]:
        assert self._small is not None
        sub = Deadline.after(deadline.remaining() * self._cfg.small_budget_fraction)
        req = dataclasses.replace(preq, model_id=self._cfg.small_model_id)
        draft = await self._attempt(self._small, req, "small_draft", sub, trace)
        if draft is None:
            return False, "small_attempt_failed"
        index = len(trace.results) - 1
        accepted, reason = await self._review(draft, constraints)
        if accepted:
            return True, reason
        trace.statuses[index] = "rejected"  # discarded: never served, still billed
        return False, reason

    async def _review(self, draft: CompletionResult, c: Constraints) -> tuple[bool, str]:
        if draft.finish_reason != "stop" or draft.error is not None:
            return False, "draft_truncated"
        report = validate(draft.text, c)
        if not report.ok:
            return False, "hard_validation_failed"
        verdict = await self._ask_judge(draft, c, report)
        if verdict.decision != "accept":
            return False, verdict.reason
        if not validate(draft.text, c).ok:  # the floor, again, on exactly what would be served
            return False, "final_validation_failed"
        return True, verdict.reason

    async def _ask_judge(
        self, draft: CompletionResult, c: Constraints, report: ValidationReport
    ) -> JudgeVerdict:
        try:
            return await asyncio.wait_for(
                self._judge.judge(JudgeInput(constraints=c, validation=report, draft=draft.text)),
                timeout=self._cfg.judge_timeout_s,
            )
        except TimeoutError:
            return JudgeVerdict("abstain", "judge_timeout")
        except Exception:  # noqa: BLE001 - a judge failure must escalate, never raise or accept
            return JudgeVerdict("abstain", "judge_error")

    # --- the strong attempt ----------------------------------------------------

    async def _run_strong(
        self,
        preq: ProviderRequest,
        c: Constraints,
        deadline: Deadline,
        trace: _Trace,
        role: AttemptRole,
        reason: str,
        rejected_draft: bool,
    ) -> CascadeOutcome:
        req = dataclasses.replace(preq, model_id=self._cfg.strong_model_id)
        result = await self._attempt(self._strong, req, role, deadline, trace)
        if result is None:
            if deadline.expired() or trace.failures[-1].status == "timeout":
                raise CascadeError("deadline_exceeded", "deadline exceeded", trace)
            if trace.failures and trace.failures[-1].error == _REPLAY_MISS:
                # A missing replay entry is its own typed error, never a provider outage and
                # never a synthesized answer (PRD section 4).
                raise CascadeError(
                    "replay_miss", "no recorded replay entry for this request", trace
                )
            if rejected_draft:
                raise CascadeError(
                    "no_valid_response", "the draft was rejected and the strong model failed", trace
                )
            raise CascadeError("provider_error", "the strong model failed", trace)
        index = len(trace.results) - 1
        if result.finish_reason not in _USABLE_FINISH or result.error is not None:
            trace.statuses[index] = "error"
            raise CascadeError(
                "provider_error", "the strong model returned an unusable result", trace
            )
        report = validate(result.text, c)
        if not report.ok:
            trace.statuses[index] = "rejected"
            codes = ",".join(sorted({v.code for v in report.violations}))
            raise CascadeError(
                "validation_failed", f"strong output failed validation: {codes}", trace
            )
        return trace.outcome(index, reason)

    # --- one attempt with bounded, safe transport retries ----------------------

    async def _attempt(
        self,
        adapter: ProviderAdapter,
        req: ProviderRequest,
        role: AttemptRole,
        deadline: Deadline,
        trace: _Trace,
    ) -> CompletionResult | None:
        retries = self._cfg.transport_retries
        while True:
            t0 = time.time()
            try:
                result = await asyncio.wait_for(
                    adapter.generate(req, deadline), timeout=max(deadline.remaining(), 0.001)
                )
            except TimeoutError:
                self._fail(trace, role, req, "timeout", "attempt timed out", t0)
                return None
            except (ProviderError, OSError) as exc:
                self._fail(trace, role, req, "error", type(exc).__name__, t0)
                if isinstance(exc, ReplayMissError):
                    return None  # a missing fixture is not a transport fault: do not retry
                if retries <= 0 or deadline.remaining() < self._cfg.min_retry_budget_s:
                    return None
                retries -= 1
                await self._sleep(min(self._cfg.retry_backoff_s, deadline.remaining()))
                continue
            trace.add(result, role, t0, time.time())
            return result

    @staticmethod
    def _fail(
        trace: _Trace,
        role: AttemptRole,
        req: ProviderRequest,
        status: AttemptStatus,
        error: str,
        t0: float,
    ) -> None:
        trace.failures.append(AttemptFailure(role, req.model_id, status, error, t0, time.time()))
