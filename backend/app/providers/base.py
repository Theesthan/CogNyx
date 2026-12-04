"""Frozen provider interface (U0). See docs/TRACKS.md before changing anything here."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from app.schemas import ExecutionMode, FinishReason, UsageSource


@dataclass(frozen=True)
class Deadline:
    """A monotonic deadline. Wall-clock changes must not extend or shorten a request."""

    at: float

    @classmethod
    def after(cls, seconds: float) -> Deadline:
        return cls(at=time.monotonic() + seconds)

    def remaining(self) -> float:
        return max(0.0, self.at - time.monotonic())

    def expired(self) -> bool:
        return self.remaining() <= 0.0


@dataclass(frozen=True)
class ProviderRequest:
    """What a provider is actually asked for, after aliasing and policy resolution."""

    model_id: str
    model_revision: str
    messages: list[dict[str, str]]
    temperature: float
    top_p: float
    max_output_tokens: int | None
    stop: list[str] | None
    response_format: dict[str, object] | None

    def cache_key(self) -> str:
        """A content hash over everything that can change the output.

        Used by the provider-level disk cache so a rerun costs nothing. This is not the
        response cache: that lives in app/cache and carries tenant scope and policy.
        """
        payload = {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "messages": self.messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_output_tokens": self.max_output_tokens,
            "stop": self.stop,
            "response_format": self.response_format,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Timings:
    queued_ms: float = 0.0
    provider_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True)
class CompletionResult:
    """A normalized completion.

    `harness_overhead_tokens` exists because the Claude CLI provider carries ~19.6k input
    tokens of preamble that has nothing to do with the request (ADR 0001). Reporting it
    inside `input_tokens` would misattribute harness cost to the user's prompt.
    """

    model_id: str
    model_revision: str
    text: str
    finish_reason: FinishReason
    input_tokens: int | None
    output_tokens: int | None
    harness_overhead_tokens: int
    cost_usd: float | None
    usage_source: UsageSource
    execution_mode: ExecutionMode
    timings: Timings = field(default_factory=Timings)
    error: str | None = None


@dataclass(frozen=True)
class StreamEvent:
    delta: str | None = None
    finish_reason: FinishReason | None = None


@dataclass(frozen=True)
class HealthStatus:
    ok: bool
    detail: str
    execution_mode: ExecutionMode


class ProviderError(RuntimeError):
    """A provider failed. Never swallowed, never replaced by another model's content."""


@runtime_checkable
class ProviderAdapter(Protocol):
    """Every model, live or replayed, is reached through exactly this surface."""

    name: str

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult: ...

    def stream(
        self, request: ProviderRequest, deadline: Deadline
    ) -> AsyncIterator[StreamEvent]: ...

    async def health(self) -> HealthStatus: ...

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None: ...
