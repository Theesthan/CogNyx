"""Frozen wire and ledger contracts (U0).

Changing anything here stops every track. See docs/TRACKS.md.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

ExecutionMode = Literal["live", "replay"]
UsageSource = Literal["provider", "tokenizer_estimate", "fixture", "unknown"]
CostBasis = Literal["actual", "estimated"]
AttemptRole = Literal[
    "small_draft",
    "strong_direct",
    "strong_escalated",
    "cache_exact",
    "cache_semantic",
]
AttemptStatus = Literal["ok", "rejected", "error", "timeout", "cancelled"]
Route = Literal["small", "strong"]
FinishReason = Literal["stop", "length", "content_filter", "error"]

ErrorCode = Literal[
    "unsupported_parameter",
    "invalid_request",
    "unauthorized",
    "forbidden",
    "payload_too_large",
    "rate_limited",
    "budget_exhausted",
    "provider_error",
    "provider_unavailable",
    "deadline_exceeded",
    "validation_failed",
    "replay_miss",
    "no_valid_response",
]

# --- request -----------------------------------------------------------------


class ChatMessage(BaseModel):
    """A text message. Multimodal content is out of scope and fails on the type."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str


class JsonSchemaFormat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["json_object", "json_schema"]
    json_schema: dict[str, object] | None = None


class ChatCompletionRequest(BaseModel):
    """The supported subset. Unknown fields are rejected, never ignored (PRD J01)."""

    model_config = ConfigDict(extra="forbid")

    model: str
    messages: Annotated[list[ChatMessage], Field(min_length=1)]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_completion_tokens: int | None = Field(default=None, gt=0, le=32_000)
    stream: bool = False
    stop: list[str] | str | None = None
    response_format: JsonSchemaFormat | None = None
    n: Literal[1] = 1


# --- response ----------------------------------------------------------------


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ResponseMessage(BaseModel):
    role: Literal["assistant"]
    content: str


class Choice(BaseModel):
    index: int
    message: ResponseMessage
    finish_reason: FinishReason


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage | None = None


class ChoiceDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None


class ChunkChoice(BaseModel):
    index: int
    delta: ChoiceDelta
    finish_reason: FinishReason | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None


# --- decisions ---------------------------------------------------------------


class RouteDecision(BaseModel):
    """Why a request went where it went. Reasons are codes, never prose invented at runtime."""

    route: Route
    p_small_success: float | None = None
    threshold: float | None = None
    policy_version: str
    model_revision: str | None = None
    reason: str


class CacheVerdict(BaseModel):
    hit: bool
    kind: Literal["exact", "semantic"] | None = None
    reason: str
    candidate_score: float | None = None
    latency_ms: float | None = None
    provenance: str | None = None


# --- the ledger row ----------------------------------------------------------


class AttemptRecord(BaseModel):
    """One row per attempt, PRD section 5 (J05), plus harness overhead per ADR 0001.

    A rejected draft, a retry, a cancellation and a failure all get a row. An unknown
    cost is None, never 0.0, because 0.0 would understate spend.
    """

    model_config = ConfigDict(extra="forbid")

    attempt_id: str
    request_id: str
    tenant_scope: str
    mode: ExecutionMode
    role: AttemptRole
    model_id: str
    provider: str
    input_tokens: int | None
    output_tokens: int | None
    harness_overhead_tokens: int
    usage_source: UsageSource
    price_table_version: str
    actual_or_estimated: CostBasis
    cost_usd: float | None
    started: float
    finished: float
    status: AttemptStatus


# --- errors ------------------------------------------------------------------


class ErrorBody(BaseModel):
    code: ErrorCode
    message: str
    param: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
