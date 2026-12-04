"""Cascade seam (U0 frozen). Track B implements the buffered verified cascade."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from app.providers.base import CompletionResult, Deadline, ProviderAdapter, ProviderRequest
from app.schemas import ChatCompletionRequest, RouteDecision


@dataclass(frozen=True)
class CascadeOutcome:
    """What the cascade settled on, and every attempt it took to get there.

    `attempts` carries the rejected drafts too: they cost tokens and must reach the ledger.
    """

    result: CompletionResult
    attempts: tuple[CompletionResult, ...]
    accepted_from: str
    judge_reason: str


@runtime_checkable
class Cascade(Protocol):
    async def run(
        self,
        request: ChatCompletionRequest,
        provider_request: ProviderRequest,
        decision: RouteDecision,
        deadline: Deadline,
    ) -> CascadeOutcome: ...


class StrongOnlyCascade:
    """The U0 default: no draft, no judge, one strong attempt. Conservative by
    construction, which is the behaviour every failure path must fall back to."""

    def __init__(self, strong: ProviderAdapter) -> None:
        self._strong = strong

    async def run(
        self,
        request: ChatCompletionRequest,
        provider_request: ProviderRequest,
        decision: RouteDecision,
        deadline: Deadline,
    ) -> CascadeOutcome:
        result = await self._strong.generate(provider_request, deadline)
        return CascadeOutcome(
            result=result,
            attempts=(result,),
            accepted_from="strong_direct",
            judge_reason="no_draft_to_judge",
        )
