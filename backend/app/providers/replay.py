"""Deterministic replay adapter.

A missing entry is an explicit error. Synthesizing an answer here would make every
downstream number a fiction (PRD J01, and the honest-metrics rule).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from app.providers.base import (
    CompletionResult,
    Deadline,
    HealthStatus,
    ProviderError,
    ProviderRequest,
    StreamEvent,
    Timings,
)


class ReplayMissError(ProviderError):
    """No recorded completion for this canonical request and model revision."""


@dataclass(frozen=True)
class ReplayEntry:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None


class ReplayAdapter:
    name = "replay"

    def __init__(self, entries: dict[str, ReplayEntry] | None = None) -> None:
        self._entries: dict[str, ReplayEntry] = dict(entries or {})

    def record(
        self,
        request: ProviderRequest,
        text: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float | None = None,
    ) -> None:
        self._entries[request.cache_key()] = ReplayEntry(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
        )

    def load_dir(self, directory: Path) -> int:
        """Load recorded fixtures. Each file holds requests paired with real responses,
        so the key is always rebuilt by the same canonicalization that looks it up."""
        loaded = 0
        for path in sorted(directory.glob("*.json")):
            with path.open(encoding="utf-8") as fh:
                doc = json.load(fh)
            for entry in doc.get("entries", []):
                req = ProviderRequest(**entry["request"])
                resp = entry["response"]
                self.record(
                    req,
                    text=resp["text"],
                    input_tokens=resp["input_tokens"],
                    output_tokens=resp["output_tokens"],
                    cost_usd=resp.get("cost_usd"),
                )
                loaded += 1
        return loaded

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        if deadline.expired():
            msg = "deadline expired before the replay lookup"
            raise ProviderError(msg)
        key = request.cache_key()
        entry = self._entries.get(key)
        if entry is None:
            msg = (
                f"no replay entry for model={request.model_id} "
                f"revision={request.model_revision} key={key[:12]}"
            )
            raise ReplayMissError(msg)
        return CompletionResult(
            model_id=request.model_id,
            model_revision=request.model_revision,
            text=entry.text,
            finish_reason="stop",
            input_tokens=entry.input_tokens,
            output_tokens=entry.output_tokens,
            harness_overhead_tokens=0,
            cost_usd=entry.cost_usd,
            usage_source="fixture",
            execution_mode="replay",
            timings=Timings(),
        )

    async def stream(
        self, request: ProviderRequest, deadline: Deadline
    ) -> AsyncIterator[StreamEvent]:
        result = await self.generate(request, deadline)
        yield StreamEvent(delta=result.text)
        yield StreamEvent(finish_reason=result.finish_reason)

    async def health(self) -> HealthStatus:
        return HealthStatus(
            ok=True, detail=f"{len(self._entries)} recorded entries", execution_mode="replay"
        )

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        # A fixture has no price. Returning 0.0 would read as "free", which is a claim.
        return None
