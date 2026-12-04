"""The chat completions endpoint.

U0 ships the minimal honest path: auth, strict validation, a cache lookup that misses,
a router that chooses strong, one cascade attempt, and a ledger row per attempt.
Track A owns this file from here and adds SSE, deadlines per stage and the full typed
error surface. The seams it calls are frozen.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import cast

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.providers.base import Deadline, ProviderError, ProviderRequest
from app.schemas import (
    AttemptRecord,
    AttemptRole,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ErrorBody,
    ErrorCode,
    ErrorResponse,
    ResponseMessage,
    Usage,
)

router = APIRouter()

# Fields a client may plausibly send that this gateway deliberately does not support.
# They are rejected with a documented 400, never ignored (PRD J01).
UNSUPPORTED_FIELDS = frozenset(
    {
        "tools",
        "tool_choice",
        "functions",
        "function_call",
        "n",
        "logprobs",
        "top_logprobs",
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
        "seed",
        "user",
        "parallel_tool_calls",
        "audio",
        "modalities",
    }
)

_HTTP_FOR_CODE: dict[ErrorCode, int] = {
    "unsupported_parameter": 400,
    "invalid_request": 400,
    "unauthorized": 401,
    "forbidden": 403,
    "payload_too_large": 413,
    "rate_limited": 429,
    "budget_exhausted": 429,
    "provider_error": 502,
    "provider_unavailable": 503,
    "deadline_exceeded": 504,
    "validation_failed": 502,
    "replay_miss": 502,
    "no_valid_response": 502,
}


def error_response(code: ErrorCode, message: str, param: str | None = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, param=param))
    return JSONResponse(status_code=_HTTP_FOR_CODE[code], content=body.model_dump())


def classify_validation_error(exc: ValidationError, payload: dict[str, object]) -> JSONResponse:
    """Say which parameter is unsupported rather than returning a generic 422."""
    offending = sorted(set(payload) & UNSUPPORTED_FIELDS)
    if offending:
        return error_response(
            "unsupported_parameter",
            f"this gateway does not support {offending[0]!r}; see docs/PRD.md section 5 (J01)",
            param=offending[0],
        )
    for err in exc.errors():
        loc = err.get("loc") or ()
        if err.get("type") == "extra_forbidden" and loc:
            name = str(loc[-1])
            return error_response(
                "unsupported_parameter", f"unknown parameter {name!r}", param=name
            )
    first = exc.errors()[0]
    where = ".".join(str(p) for p in (first.get("loc") or ()))
    return error_response(
        "invalid_request", first.get("msg", "invalid request"), param=where or None
    )


def authorize(request: Request) -> JSONResponse | str:
    """Returns the tenant scope, or an error response.

    With no keys configured the gateway is loopback-only and every caller is the local
    tenant. Once keys exist, a bad key never reaches a provider (PRD J06).
    """
    settings = request.app.state.settings
    header = request.headers.get("authorization", "")
    token = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
    if not settings.api_keys:
        return "local"
    if not token:
        return error_response("unauthorized", "a bearer API key is required")
    if token not in settings.api_keys:
        return error_response("unauthorized", "unknown API key")
    # A digest of the WHOLE token: a prefix would merge keys like sk-live-... into one tenant.
    return "key:" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, response: Response) -> Response:
    app_state = request.app.state
    settings = app_state.settings
    request_id = request.headers.get("x-request-id") or f"req_{uuid.uuid4().hex[:16]}"

    scope = authorize(request)
    if isinstance(scope, JSONResponse):
        scope.headers["x-request-id"] = request_id
        return scope

    raw = await request.body()
    if len(raw) > settings.max_body_bytes:
        return error_response("payload_too_large", f"body exceeds {settings.max_body_bytes} bytes")

    try:
        payload = await request.json()
    except ValueError:
        return error_response("invalid_request", "body is not valid JSON")
    if not isinstance(payload, dict):
        return error_response("invalid_request", "body must be a JSON object")

    try:
        parsed = ChatCompletionRequest.model_validate(payload)
    except ValidationError as exc:
        err = classify_validation_error(exc, payload)
        err.headers["x-request-id"] = request_id
        return err

    if parsed.model not in settings.model_aliases:
        return error_response(
            "invalid_request", f"unknown model alias {parsed.model!r}", param="model"
        )
    if parsed.stream:
        # Track A implements SSE. U0 refuses rather than pretending to stream.
        return error_response(
            "unsupported_parameter", "streaming is not implemented in U0", param="stream"
        )

    deadline = Deadline.after(settings.request_deadline_s)

    verdict = await app_state.cache.lookup(parsed, scope)
    if verdict.hit:
        return error_response("no_valid_response", "cache returned a hit U0 cannot serve")

    decision = await app_state.router.decide(parsed, None)
    model_id = settings.small_model if decision.route == "small" else settings.strong_model
    provider_request = ProviderRequest(
        model_id=model_id,
        model_revision=app_state.model_revision,
        messages=[m.model_dump() for m in parsed.messages],
        temperature=parsed.temperature,
        top_p=parsed.top_p,
        max_output_tokens=parsed.max_completion_tokens,
        stop=[parsed.stop] if isinstance(parsed.stop, str) else parsed.stop,
        response_format=parsed.response_format.model_dump() if parsed.response_format else None,
    )

    started = time.time()
    try:
        outcome = await app_state.cascade.run(parsed, provider_request, decision, deadline)
    except ProviderError as exc:
        _record(app_state, request_id, scope, model_id, started, status="error", attempts=())
        return error_response("provider_error", str(exc))

    _record(
        app_state,
        request_id,
        scope,
        model_id,
        started,
        status="ok",
        attempts=outcome.attempts,
        accepted_from=outcome.accepted_from,
    )

    result = outcome.result
    body = ChatCompletionResponse(
        id=f"chatcmpl_{request_id}",
        created=int(started),
        model=parsed.model,
        choices=[
            Choice(
                index=0,
                message=ResponseMessage(role="assistant", content=result.text),
                finish_reason=result.finish_reason,
            )
        ],
        usage=(
            Usage(
                prompt_tokens=result.input_tokens,
                completion_tokens=result.output_tokens,
                total_tokens=result.input_tokens + result.output_tokens,
            )
            if result.input_tokens is not None and result.output_tokens is not None
            else None
        ),
    )
    response.headers["x-request-id"] = request_id
    response.headers["x-cognyx-route"] = decision.route
    return JSONResponse(
        content=body.model_dump(),
        headers={
            "x-request-id": request_id,
            "x-cognyx-route": decision.route,
            "x-cognyx-mode": result.execution_mode,
        },
    )


_ROLES: frozenset[str] = frozenset(
    {"small_draft", "strong_direct", "strong_escalated", "cache_exact", "cache_semantic"}
)


def _as_role(raw: str) -> AttemptRole:
    """Never widen the ledger's role vocabulary at runtime: an unknown role would make
    the attempt ledger unqueryable, so it falls back to the conservative label."""
    return cast("AttemptRole", raw) if raw in _ROLES else "strong_direct"


def _record(
    app_state: object,
    request_id: str,
    tenant_scope: str,
    model_id: str,
    started: float,
    status: str,
    attempts: tuple[object, ...],
    accepted_from: str = "",
) -> None:
    """One ledger row per attempt. An error still gets a row: it still cost time."""
    ledger = app_state.ledger  # type: ignore[attr-defined]
    settings = app_state.settings  # type: ignore[attr-defined]
    if not attempts:
        ledger.write_attempt(
            AttemptRecord(
                attempt_id=f"att_{uuid.uuid4().hex[:12]}",
                request_id=request_id,
                tenant_scope=tenant_scope,
                mode=settings.execution_mode,
                role="strong_direct",
                model_id=model_id,
                provider="unknown",
                input_tokens=None,
                output_tokens=None,
                harness_overhead_tokens=0,
                usage_source="unknown",
                price_table_version=settings.price_table_version,
                actual_or_estimated="estimated",
                cost_usd=None,
                started=started,
                finished=time.time(),
                status="error",
            )
        )
        return
    for index, attempt in enumerate(attempts):
        is_last = index == len(attempts) - 1
        role = accepted_from if is_last and accepted_from else "small_draft"
        ledger.write_attempt(
            AttemptRecord(
                attempt_id=f"att_{uuid.uuid4().hex[:12]}",
                request_id=request_id,
                tenant_scope=tenant_scope,
                mode=attempt.execution_mode,  # type: ignore[attr-defined]
                role=_as_role(role),
                model_id=attempt.model_id,  # type: ignore[attr-defined]
                provider=app_state.provider_name,  # type: ignore[attr-defined]
                input_tokens=attempt.input_tokens,  # type: ignore[attr-defined]
                output_tokens=attempt.output_tokens,  # type: ignore[attr-defined]
                harness_overhead_tokens=attempt.harness_overhead_tokens,  # type: ignore[attr-defined]
                usage_source=attempt.usage_source,  # type: ignore[attr-defined]
                price_table_version=settings.price_table_version,
                actual_or_estimated="actual" if attempt.cost_usd is not None else "estimated",  # type: ignore[attr-defined]
                cost_usd=attempt.cost_usd,  # type: ignore[attr-defined]
                started=started,
                finished=time.time(),
                status="ok" if is_last and status == "ok" else "rejected",
            )
        )
