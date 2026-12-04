"""Track A API tests: scope derivation, typed errors, SSE streaming, cache in the request path.

The official `openai` SDK is not installed (disk budget), so SSE is parsed here by a small
decoder that follows the same rules as the SDK's: `data:` lines, `[DONE]` terminator, comment
lines ignored, an object with an `error` key raises. Every chunk is also validated against the
frozen `ChatCompletionChunk` schema.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import chat
from app.auth import GatewayError
from app.cache.factory import build_cache
from app.cascade import CascadeOutcome
from app.config import Settings
from app.main import create_app
from app.providers.base import CompletionResult, ProviderError, Timings
from app.providers.replay import ReplayMissError
from app.schemas import ChatCompletionChunk, ErrorCode

BODY: dict[str, Any] = {
    "model": "cognyx-auto",
    "messages": [{"role": "user", "content": "Define entropy."}],
}


def completion(text: str, finish: str = "stop", tokens: tuple[int | None, int | None] = (5, 2)):  # type: ignore[no-untyped-def]
    return CompletionResult(
        model_id="claude-sonnet-5-5",
        model_revision="cli-unversioned",
        text=text,
        finish_reason=finish,  # type: ignore[arg-type]
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        harness_overhead_tokens=0,
        cost_usd=None,
        usage_source="fixture",
        execution_mode="replay",
        timings=Timings(),
    )


class FakeCascade:
    def __init__(
        self,
        text: str = "Disorder.",
        *,
        finish: str = "stop",
        delay: float = 0.0,
        raises: BaseException | None = None,
        tokens: tuple[int | None, int | None] = (5, 2),
        draft: str | None = None,
    ) -> None:
        self.text, self.finish, self.delay, self.raises = text, finish, delay, raises
        self.tokens, self.draft = tokens, draft
        self.calls = 0
        self.started = asyncio.Event() if False else None

    async def run(self, request, provider_request, decision, deadline):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises:
            raise self.raises
        result = completion(self.text, self.finish, self.tokens)
        attempts = (completion(self.draft),) if self.draft else ()
        return CascadeOutcome(
            result, (*attempts, result), "strong_escalated" if self.draft else "strong_direct", "t"
        )


def make_app(cascade: FakeCascade | None = None, *, cache: bool = True, **settings: Any):  # type: ignore[no-untyped-def]
    s = replace(Settings(), **settings)
    app = create_app(s)
    if cascade is not None:
        app.state.cascade = cascade
    if cache:
        app.state.cache = build_cache(s, app.state.model_revision)
    return app


def make_client(cascade: FakeCascade | None = None, **kw: Any) -> TestClient:
    return TestClient(make_app(cascade, **kw))


def sse_data(text: str) -> list[str]:
    """The `data:` payloads of an SSE body, comments dropped."""
    out = []
    for block in text.split("\n\n"):
        lines = [ln for ln in block.split("\n") if ln and not ln.startswith(":")]
        if lines:
            out.append("\n".join(ln[5:].lstrip() for ln in lines if ln.startswith("data:")))
    return out


def stream_chunks(text: str) -> tuple[list[ChatCompletionChunk], bool, dict[str, Any] | None]:
    chunks: list[ChatCompletionChunk] = []
    done, error = False, None
    for data in sse_data(text):
        if data == "[DONE]":
            done = True
            continue
        obj = json.loads(data)
        if "error" in obj:
            error = obj["error"]
        else:
            chunks.append(ChatCompletionChunk.model_validate(obj))
    return chunks, done, error


def stream_body(**extra: Any) -> dict[str, Any]:
    return {**BODY, "stream": True, **extra}


# --- scope derivation (coordinator-reported security fix) ---------------------------


def test_keys_sharing_an_eight_character_prefix_get_different_scopes() -> None:
    class Req:
        def __init__(self, key: str) -> None:
            self.headers = {"authorization": f"Bearer {key}"}
            state = type(
                "S",
                (),
                {"settings": replace(Settings(), api_keys=("sk-live-aaaa", "sk-live-bbbb"))},
            )()
            self.app = type("A", (), {"state": state})()

    a, b = chat.authorize(Req("sk-live-aaaa")), chat.authorize(Req("sk-live-bbbb"))  # type: ignore[arg-type]
    assert isinstance(a, str) and isinstance(b, str)
    assert a != b
    assert "sk-live" not in a, "a raw token prefix must never be the scope"


def auth(key: str) -> dict[str, str]:
    return {"authorization": f"Bearer {key}"}


def test_cache_entry_of_one_key_is_invisible_to_a_prefix_sibling() -> None:
    cascade = FakeCascade()
    client = make_client(cascade, api_keys=("sk-live-aaaa", "sk-live-bbbb"))
    for _ in range(2):
        assert (
            client.post("/v1/chat/completions", json=BODY, headers=auth("sk-live-aaaa")).status_code
            == 200
        )
    assert cascade.calls == 1, "same key: the second request is a cache hit"
    assert (
        client.post("/v1/chat/completions", json=BODY, headers=auth("sk-live-bbbb")).status_code
        == 200
    )
    assert cascade.calls == 2, "a different key must miss, even with a shared prefix"


# --- the supported subset ------------------------------------------------------------


def test_completion_shape_usage_and_headers_via_the_replay_adapter() -> None:
    client = TestClient(create_app())
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "cognyx-auto", "messages": [{"role": "user", "content": "2+2?"}]},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0] == {
        "index": 0,
        "message": {"role": "assistant", "content": "4"},
        "finish_reason": "stop",
    }
    assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 1, "total_tokens": 8}
    assert resp.headers["x-cognyx-mode"] == "replay"
    assert resp.headers["x-request-id"]


def test_usage_is_null_when_the_provider_reported_none() -> None:
    client = make_client(FakeCascade(tokens=(None, None)))
    assert client.post("/v1/chat/completions", json=BODY).json()["usage"] is None


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
        ({"tool_choice": "auto"}, "tool_choice"),
        ({"functions": []}, "functions"),
        ({"n": 2}, "n"),
        ({"logprobs": True}, "logprobs"),
        ({"seed": 1}, "seed"),
        ({"stream_options": {"include_usage": True}}, "stream_options"),
        ({"frequency_penalty": 0.5}, "frequency_penalty"),
        ({"mystery_field": 1}, "mystery_field"),
    ],
)
def test_unsupported_parameters_are_a_400_naming_the_parameter(
    extra: dict[str, Any], param: str
) -> None:
    client = make_client(FakeCascade())
    resp = client.post("/v1/chat/completions", json={**BODY, **extra})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "unsupported_parameter"
    assert resp.json()["error"]["param"] == param
    assert resp.headers["x-request-id"]


def test_multimodal_content_is_a_400_naming_the_field() -> None:
    parts = [{"type": "image_url", "image_url": {"url": "http://x/y.png"}}]
    resp = make_client(FakeCascade()).post(
        "/v1/chat/completions",
        json={"model": "cognyx-auto", "messages": [{"role": "user", "content": parts}]},
    )
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["code"] == "unsupported_parameter"
    assert err["param"] == "messages.0.content"


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "cognyx-auto"},
        {"model": "cognyx-auto", "messages": []},
        {**BODY, "temperature": 3.0},
        {"model": "cognyx-auto", "messages": [{"role": "tool", "content": "x"}]},
        {**BODY, "model": "no-such-model"},
        {**BODY, "max_completion_tokens": 0},
    ],
)
def test_invalid_requests_are_a_400(payload: dict[str, Any]) -> None:
    resp = make_client(FakeCascade()).post("/v1/chat/completions", json=payload)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] in {"invalid_request", "unsupported_parameter"}


def test_non_json_and_non_object_bodies_are_a_400() -> None:
    client = make_client(FakeCascade())
    assert client.post("/v1/chat/completions", content=b"{nope").status_code == 400
    assert client.post("/v1/chat/completions", json=[1, 2]).status_code == 400


# --- the typed error surface ---------------------------------------------------------


def test_401_never_reaches_a_provider() -> None:
    cascade = FakeCascade()
    client = make_client(cascade, api_keys=("good-key-1",))
    assert client.post("/v1/chat/completions", json=BODY).status_code == 401
    assert client.post("/v1/chat/completions", json=BODY, headers=auth("bad")).status_code == 401
    assert cascade.calls == 0
    assert (
        client.post("/v1/chat/completions", json=BODY, headers=auth("good-key-1")).status_code
        == 200
    )


@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("forbidden", 403),
        ("rate_limited", 429),
        ("budget_exhausted", 429),
        ("payload_too_large", 413),
    ],
)
def test_admission_seam_maps_to_403_429_413(code: ErrorCode, status: int) -> None:
    """The seam returns a GatewayError, so a refusal carries its own status, param and
    headers: a quota refusal can be the 429 WITH retry-after that J06 requires."""

    class Deny:
        async def admit(
            self, tenant_scope: str, request: Any, *, body_bytes: int
        ) -> GatewayError:
            return GatewayError(code, "denied by policy", headers={"retry-after": "7"})

    cascade = FakeCascade()
    app = make_app(cascade)
    app.state.admission = Deny()
    resp = TestClient(app).post("/v1/chat/completions", json=BODY)
    assert resp.status_code == status
    assert resp.json()["error"]["code"] == code
    assert resp.headers["retry-after"] == "7"
    assert resp.headers["x-request-id"]
    assert cascade.calls == 0


def test_413_for_an_oversized_body() -> None:
    cascade = FakeCascade()
    client = make_client(cascade, max_body_bytes=200)
    big = {**BODY, "messages": [{"role": "user", "content": "x" * 1000}]}
    resp = client.post("/v1/chat/completions", json=big)
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "payload_too_large"
    assert cascade.calls == 0


def unavailable() -> ProviderError:
    err = ProviderError("down")
    err.__cause__ = httpx.ConnectError("refused")
    return err


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (ProviderError("boom"), 502, "provider_error"),
        (ReplayMissError("no entry"), 502, "replay_miss"),
        (unavailable(), 503, "provider_unavailable"),
        (TimeoutError(), 504, "deadline_exceeded"),
    ],
)
def test_provider_failures_are_typed_and_leave_a_ledger_row(
    exc: BaseException, status: int, code: str
) -> None:
    app = make_app(FakeCascade(raises=exc))
    # TimeoutError from a provider is raised through ProviderError in real adapters
    resp = TestClient(app).post(
        "/v1/chat/completions", json=BODY, headers={"x-request-id": "rid-1"}
    )
    assert (resp.status_code, resp.json()["error"]["code"]) == (status, code)
    assert resp.headers["x-request-id"] == "rid-1"
    assert app.state.ledger.attempts_for("rid-1"), "a failed attempt still costs and is recorded"
    assert "boom" not in resp.text, "provider detail must not leak"


def test_deadline_exceeded_is_504_with_a_timeout_row_and_nothing_cached() -> None:
    app = make_app(FakeCascade(delay=1.0), request_deadline_s=0.1)
    client = TestClient(app)
    resp = client.post("/v1/chat/completions", json=BODY, headers={"x-request-id": "rid-t"})
    assert resp.status_code == 504
    assert resp.json()["error"]["code"] == "deadline_exceeded"
    assert [a.status for a in app.state.ledger.attempts_for("rid-t")] == ["timeout"]
    assert app.state.cache.exact.size == 0


def test_invalid_output_for_a_schema_is_a_typed_error_never_a_success() -> None:
    app = make_app(FakeCascade(text="not json at all"))
    body = {**BODY, "response_format": {"type": "json_object"}}
    resp = TestClient(app).post("/v1/chat/completions", json=body)
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "validation_failed"
    assert app.state.cache.exact.size == 0


def test_a_rejected_draft_is_ledgered_and_never_served() -> None:
    app = make_app(FakeCascade(text="STRONG ANSWER", draft="REJECTED DRAFT"))
    resp = TestClient(app).post(
        "/v1/chat/completions", json=BODY, headers={"x-request-id": "rid-d"}
    )
    assert "REJECTED DRAFT" not in resp.text
    assert [a.status for a in app.state.ledger.attempts_for("rid-d")] == ["rejected", "ok"]


def test_router_and_cache_failures_degrade_instead_of_failing() -> None:
    class BrokenRouter:
        async def decide(self, request: Any, features: Any) -> Any:
            raise RuntimeError("router down")

    class BrokenCache:
        async def lookup_served(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("cache down")

        async def store_served(self, *a: Any, **k: Any) -> bool:
            raise RuntimeError("cache down")

    cascade = FakeCascade()
    app = make_app(cascade)
    app.state.router = BrokenRouter()
    app.state.cache = BrokenCache()
    resp = TestClient(app).post("/v1/chat/completions", json=BODY)
    assert resp.status_code == 200
    assert resp.headers["x-cognyx-route"] == "strong"


# --- SSE streaming -------------------------------------------------------------------


def test_stream_is_sse_with_role_content_final_chunk_usage_and_done() -> None:
    text = "Entropy is a measure of disorder in a system.\nIt tends to increase."
    client = make_client(FakeCascade(text=text))
    resp = client.post("/v1/chat/completions", json=stream_body())
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    chunks, done, error = stream_chunks(resp.text)
    assert done and error is None
    assert resp.text.rstrip().endswith("data: [DONE]")
    assert chunks[0].choices[0].delta.role == "assistant"
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == text
    assert all(c.object == "chat.completion.chunk" for c in chunks)
    assert {c.id for c in chunks} == {chunks[0].id}
    assert {c.choices[0].index for c in chunks} == {0}
    final = chunks[-1]
    assert final.choices[0].finish_reason == "stop"
    assert final.usage and final.usage.total_tokens == 7
    assert all(c.choices[0].finish_reason is None for c in chunks[:-1])


def test_stream_chunking_is_lossless_for_odd_text() -> None:
    odd = "  leading\ttabs\n\n  unicode é中\U0001f600   trailing  "
    for size in (1, 5, 48):
        assert "".join(chat.split_chunks(odd, size)) == odd
    assert chat.split_chunks("", 10) == []


def test_stream_is_labelled_as_buffered_and_the_docs_say_so() -> None:
    resp = make_client(FakeCascade()).post("/v1/chat/completions", json=stream_body())
    assert resp.headers["x-cognyx-stream"] == "buffered-verified-chunked"
    doc = chat.__doc__ or ""
    assert "not live token generation" in doc.lower()


def test_stream_failure_after_headers_is_a_documented_error_event_without_done() -> None:
    client = make_client(FakeCascade(raises=ProviderError("boom")))
    resp = client.post("/v1/chat/completions", json=stream_body())
    assert resp.status_code == 200
    chunks, done, error = stream_chunks(resp.text)
    assert error and error["code"] == "provider_error"
    assert chunks == [] and not done, "no content, no [DONE], nothing spliced in"


def test_stream_deadline_is_an_in_stream_error() -> None:
    client = make_client(FakeCascade(delay=1.0), request_deadline_s=0.1)
    _, done, error = stream_chunks(client.post("/v1/chat/completions", json=stream_body()).text)
    assert error and error["code"] == "deadline_exceeded" and not done


def test_stream_validation_failure_is_an_error_event_not_content() -> None:
    client = make_client(FakeCascade(text="plain text"))
    body = stream_body(response_format={"type": "json_object"})
    chunks, done, error = stream_chunks(client.post("/v1/chat/completions", json=body).text)
    assert error and error["code"] == "validation_failed" and not chunks and not done


@pytest.mark.parametrize(
    "payload",
    [stream_body(tools=[]), stream_body(model="nope"), {"stream": True}],
)
def test_errors_before_the_headers_are_plain_http_errors_even_when_streaming(
    payload: dict[str, Any],
) -> None:
    resp = make_client(FakeCascade()).post("/v1/chat/completions", json=payload)
    assert resp.status_code == 400
    assert resp.headers["content-type"].startswith("application/json")


def test_stream_through_the_replay_adapter() -> None:
    resp = TestClient(create_app()).post(
        "/v1/chat/completions",
        json={
            "model": "cognyx-auto",
            "messages": [{"role": "user", "content": "2+2?"}],
            "stream": True,
        },
    )
    chunks, done, _ = stream_chunks(resp.text)
    assert done and "".join(c.choices[0].delta.content or "" for c in chunks) == "4"


async def test_cancelling_a_stream_cancels_the_cascade_and_ledgers_a_cancelled_row() -> None:
    cascade = FakeCascade(delay=30.0)
    app = make_app(cascade)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        task = asyncio.create_task(
            client.post(
                "/v1/chat/completions", json=stream_body(), headers={"x-request-id": "rid-c"}
            )
        )
        for _ in range(100):
            if cascade.calls:
                break
            await asyncio.sleep(0.02)
        assert cascade.calls == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        for _ in range(100):
            if app.state.ledger.attempts_for("rid-c"):
                break
            await asyncio.sleep(0.02)
    assert [a.status for a in app.state.ledger.attempts_for("rid-c")] == ["cancelled"]


# --- the cache in the request path ----------------------------------------------------


def test_second_identical_request_is_an_exact_cache_hit_with_a_ledger_row() -> None:
    cascade = FakeCascade()
    app = make_app(cascade)
    client = TestClient(app)
    first = client.post("/v1/chat/completions", json=BODY)
    second = client.post("/v1/chat/completions", json=BODY, headers={"x-request-id": "rid-h"})
    assert cascade.calls == 1
    assert first.headers["x-cognyx-cache"] == "miss"
    assert second.headers["x-cognyx-cache"] == "hit-exact"
    assert second.json()["choices"][0]["message"]["content"] == "Disorder."
    assert second.json()["usage"] is None, "no tokens were spent, none are invented"
    rows = app.state.ledger.attempts_for("rid-h")
    assert [(r.role, r.provider, r.cost_usd, r.status) for r in rows] == [
        ("cache_exact", "cache", None, "ok")
    ]


def test_cache_hit_can_be_streamed_and_still_never_calls_the_provider() -> None:
    cascade = FakeCascade()
    client = make_client(cascade)
    client.post("/v1/chat/completions", json=BODY)
    resp = client.post("/v1/chat/completions", json=stream_body())
    chunks, done, _ = stream_chunks(resp.text)
    assert done and "".join(c.choices[0].delta.content or "" for c in chunks) == "Disorder."
    assert cascade.calls == 1


def test_sampling_pii_and_time_sensitive_requests_bypass_the_cache() -> None:
    cascade = FakeCascade()
    client = make_client(cascade)
    for payload in (
        {**BODY, "temperature": 0.7},
        {
            "model": "cognyx-auto",
            "messages": [{"role": "user", "content": "Email me at a@b.example"}],
        },
        {
            "model": "cognyx-auto",
            "messages": [{"role": "user", "content": "What is the weather today?"}],
        },
    ):
        client.post("/v1/chat/completions", json=payload)
        again = client.post("/v1/chat/completions", json=payload)
        assert again.headers["x-cognyx-cache"] == "bypass"
    assert cascade.calls == 6


def test_errors_and_partial_answers_are_never_cached() -> None:
    cascade = FakeCascade(finish="length")
    client = make_client(cascade)
    client.post("/v1/chat/completions", json=BODY)
    client.post("/v1/chat/completions", json=BODY)
    assert cascade.calls == 2, "a truncated answer is served but never cached"
    failing = FakeCascade(raises=ProviderError("x"))
    client2 = make_client(failing)
    client2.post("/v1/chat/completions", json=BODY)
    client2.post("/v1/chat/completions", json=BODY)
    assert failing.calls == 2


def test_client_cache_control_no_cache_bypasses_lookup_and_store() -> None:
    cascade = FakeCascade()
    client = make_client(cascade)
    for _ in range(2):
        client.post("/v1/chat/completions", json=BODY, headers={"cache-control": "no-cache"})
    assert cascade.calls == 2
    assert client.post("/v1/chat/completions", json=BODY).headers["x-cognyx-cache"] == "miss"


def test_kill_switch_stops_serving_from_the_cache() -> None:
    cascade = FakeCascade()
    app = make_app(cascade)
    client = TestClient(app)
    client.post("/v1/chat/completions", json=BODY)
    app.state.cache.set_enabled(False)
    client.post("/v1/chat/completions", json=BODY)
    assert cascade.calls == 2
