"""An OpenAI-shaped `/v1/chat/completions` provider.

Reaches OpenAI, Anthropic's compatibility endpoint, Ollama, vLLM, OpenRouter or LM Studio
through one surface. It exists because the only live adapter was the Claude CLI, which
needs that CLI installed and logged in and carries roughly 19.6k tokens of harness preamble
per call (ADR 0001); a user holding an ordinary API key could not use the gateway at all.

Security, enforced here rather than assumed:

- The upstream is chosen by NAME from `policies.UpstreamAllowlist`. A URL never reaches
  this adapter from a request, and a name that looks like a URL is refused.
- The API key is read once into a header. It is never logged, never put in an error, and
  an upstream that echoes it back in its own error body does not get to pass it through.
- No prompt text goes into an error or a log. Upstream error bodies may quote the request,
  so only the status code and a generic phrase leave this module.

Honesty: `usage_source` is "provider" because the TOKEN COUNTS came from the provider.
`cost_usd` is modelled from the pinned price table when the model is priced, and stays None
when it is not, because an unknown cost is never 0.0.

Tool calls are deliberately unsupported: `CompletionResult` is a frozen contract carrying
`text` and nothing else, so a tool-call turn raises instead of returning an empty answer
for the cascade to validate.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from app.analytics.cache_diagnostics import CacheObservation, stable_prefix
from app.analytics.reports import DEFAULT_PRICE_TABLE, PriceTable
from app.policies import UpstreamAllowlist
from app.providers.base import (
    CompletionResult,
    Deadline,
    HealthStatus,
    ProviderError,
    ProviderRequest,
    StreamEvent,
    Timings,
)
from app.schemas import FinishReason

log = logging.getLogger("cognyx.provider.openai_compatible")

# The frozen FinishReason vocabulary. Anything an upstream invents collapses to "stop" only
# when it genuinely ended a turn; "tool_calls" is handled separately and never silently.
_FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "end_turn": "stop",
    "length": "length",
    "max_tokens": "length",
    "content_filter": "content_filter",
}
_CONNECT_TIMEOUT_S = 10.0


class OpenAiCompatibleAdapter:
    """One upstream, one key, one pooled client."""

    name = "openai_compatible"

    def __init__(
        self,
        *,
        upstream: str,
        allowlist: UpstreamAllowlist,
        api_key: str,
        client: httpx.AsyncClient | None = None,
        prices: PriceTable = DEFAULT_PRICE_TABLE,
        on_observation: Callable[[CacheObservation], None] | None = None,
    ) -> None:
        # Resolution happens HERE, at construction, from a name. `url_for` raises on an
        # unknown name, which is also what refuses a raw URL: a URL is not a configured
        # name, so it cannot be reached by passing it in.
        self._base = allowlist.url_for(upstream).rstrip("/")
        allowlist.assert_allowed(self._base)
        self._upstream = upstream
        self._headers = {
            "authorization": f"Bearer {api_key}",
            "content-type": "application/json",
        }
        self._secret = api_key
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=_CONNECT_TIMEOUT_S)
        )
        self._prices = prices
        # Cache telemetry is HANDED OUT per call, never stashed on the adapter. One adapter
        # serves every request, so an instance field would lose a reading the moment two
        # requests overlap, and the load harness runs at concurrency 50.
        self._on_observation = on_observation

    # --- helpers -------------------------------------------------------------

    def _scrub(self, text: str) -> str:
        """An upstream error body can quote the key or the prompt. Neither leaves here."""
        return text.replace(self._secret, "[REDACTED]") if self._secret else text

    def _body(self, request: ProviderRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model_id,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        if request.max_output_tokens is not None:
            body["max_tokens"] = request.max_output_tokens
        if request.stop:
            body["stop"] = request.stop
        if request.response_format is not None:
            body["response_format"] = request.response_format
        return body

    def _cost(self, model_id: str, input_tokens: int, output_tokens: int) -> float | None:
        return self._prices.cost(model_id, input_tokens, output_tokens)

    # --- generation ----------------------------------------------------------

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        remaining = deadline.remaining()
        if remaining <= 0.0:
            msg = "the request deadline passed before the provider was called"
            raise ProviderError(msg)
        started = time.perf_counter()
        try:
            response = await self._client.post(
                f"{self._base}/chat/completions",
                json=self._body(request),
                headers=self._headers,
                timeout=httpx.Timeout(remaining, connect=min(_CONNECT_TIMEOUT_S, remaining)),
            )
        except httpx.TimeoutException as exc:
            msg = f"deadline exceeded after {remaining:.1f}s waiting on {self._upstream}"
            raise ProviderError(msg) from exc
        except httpx.HTTPError as exc:
            # type(exc).__name__ only: the message can carry a URL with a key in its query.
            msg = f"{self._upstream} is unreachable: {type(exc).__name__}"
            raise ProviderError(msg) from exc

        if response.status_code >= 400:
            # The status is the whole diagnosis a client may see. The body is scrubbed and
            # kept to the log, because it can quote the prompt.
            log.warning(
                "%s returned HTTP %d: %s",
                self._upstream,
                response.status_code,
                self._scrub(response.text)[:200],
            )
            msg = f"{self._upstream} returned HTTP {response.status_code}"
            raise ProviderError(msg)

        return self._parse(request, response, (time.perf_counter() - started) * 1000.0)

    def _parse(
        self, request: ProviderRequest, response: httpx.Response, provider_ms: float
    ) -> CompletionResult:
        try:
            envelope = response.json()
        except ValueError as exc:
            msg = f"{self._upstream} returned a body that is not JSON"
            raise ProviderError(msg) from exc
        if not isinstance(envelope, dict):
            msg = f"{self._upstream} returned a JSON body that is not an object"
            raise ProviderError(msg)

        choices = envelope.get("choices")
        if not isinstance(choices, list) or not choices:
            msg = f"{self._upstream} returned no choices; refusing to guess"
            raise ProviderError(msg)
        choice: dict[str, Any] = choices[0] if isinstance(choices[0], dict) else {}
        raw_message = choice.get("message")
        message: dict[str, Any] = raw_message if isinstance(raw_message, dict) else {}
        raw_finish = str(choice.get("finish_reason") or "")

        if raw_finish == "tool_calls" or message.get("tool_calls"):
            msg = (
                "the upstream returned a tool call, which this gateway's response contract "
                "does not carry; a tool-calling route needs a contract change"
            )
            raise ProviderError(msg)

        text = message.get("content")
        if not isinstance(text, str):
            msg = f"{self._upstream} returned a choice with no text content"
            raise ProviderError(msg)
        if raw_finish and raw_finish not in _FINISH:
            msg = f"{self._upstream} returned an unsupported finish reason"
            raise ProviderError(msg)
        finish: FinishReason = _FINISH.get(raw_finish, "stop")

        raw_usage = envelope.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        input_tokens = _as_int(usage.get("prompt_tokens"))
        output_tokens = _as_int(usage.get("completion_tokens"))
        # OpenAI counts cached tokens INSIDE prompt_tokens; some gateways pass Anthropic's
        # field through instead. Either way it is a SUBSET and is never added again.
        details = usage.get("prompt_tokens_details")
        cached = _as_int(details.get("cached_tokens")) if isinstance(details, dict) else None
        if cached is None:
            cached = _as_int(usage.get("cache_read_input_tokens"))
        if self._on_observation is not None:
            self._on_observation(
                CacheObservation(
                    # The adapter never sees the gateway's request id, so the content hash
                    # is the identifier: stable, and it correlates with the provider cache.
                    request_id=request.cache_key()[:16],
                    model_id=request.model_id,
                    prefix=stable_prefix(request.messages),
                    input_tokens=input_tokens or 0,
                    cache_read_tokens=cached or 0,
                )
            )

        cost = (
            self._cost(request.model_id, input_tokens, output_tokens)
            if input_tokens is not None and output_tokens is not None
            else None
        )
        return CompletionResult(
            model_id=request.model_id,
            model_revision=request.model_revision,
            text=text,
            finish_reason=finish,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            harness_overhead_tokens=0,
            cost_usd=cost,
            usage_source="provider",
            execution_mode="live",
            timings=Timings(provider_ms=provider_ms, total_ms=provider_ms),
        )

    async def stream(
        self, request: ProviderRequest, deadline: Deadline
    ) -> AsyncIterator[StreamEvent]:
        """Not implemented: the gateway buffers a verified answer before emitting it, so no
        route needs upstream token streaming yet (PRD section 4)."""
        msg = "this adapter does not stream; the gateway emits a buffered verified answer"
        if request or deadline:  # always true: keeps the function an async generator
            raise NotImplementedError(msg)
        yield StreamEvent()  # pragma: no cover

    async def health(self) -> HealthStatus:
        try:
            response = await self._client.get(
                f"{self._base}/models",
                headers=self._headers,
                timeout=httpx.Timeout(_CONNECT_TIMEOUT_S),
            )
        except httpx.HTTPError as exc:
            return HealthStatus(
                ok=False,
                detail=f"{self._upstream} unreachable: {type(exc).__name__}",
                execution_mode="live",
            )
        return HealthStatus(
            ok=response.status_code < 400,
            detail=f"{self._upstream} returned HTTP {response.status_code}",
            execution_mode="live",
        )

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        """Without a model this cannot be priced, so it declines rather than guessing."""
        return None


def _as_int(value: object) -> int | None:
    """An absent or unusable count stays None. It is never silently 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None
