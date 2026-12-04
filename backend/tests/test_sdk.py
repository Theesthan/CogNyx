"""Track A API tests: scope derivation, typed errors, SSE, cache in the request path."""

from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient

from app.cache.factory import build_cache
from app.config import Settings
from app.main import create_app
from app.providers.base import CompletionResult, Timings
from app.cascade import CascadeOutcome

BODY = {"model": "cognyx-auto", "messages": [{"role": "user", "content": "Define entropy."}]}


class CountingCascade:
    def __init__(self, text: str = "Disorder.") -> None:
        self.calls = 0
        self.text = text

    async def run(self, request, provider_request, decision, deadline):  # type: ignore[no-untyped-def]
        self.calls += 1
        result = CompletionResult(
            model_id="claude-sonnet-5-5",
            model_revision="cli-unversioned",
            text=self.text,
            finish_reason="stop",
            input_tokens=5,
            output_tokens=2,
            harness_overhead_tokens=0,
            cost_usd=None,
            usage_source="fixture",
            execution_mode="replay",
            timings=Timings(),
        )
        return CascadeOutcome(result, (result,), "strong_direct", "test")


def make_client(keys: tuple[str, ...], cascade: CountingCascade) -> TestClient:
    settings = replace(Settings(), api_keys=keys)
    app = create_app(settings)
    app.state.cascade = cascade
    app.state.cache = build_cache(settings, app.state.model_revision)
    return TestClient(app)


def post(client: TestClient, key: str) -> object:
    return client.post(
        "/v1/chat/completions", json=BODY, headers={"authorization": f"Bearer {key}"}
    )


def test_keys_sharing_an_eight_character_prefix_get_different_scopes() -> None:
    from app.api.chat import authorize

    class Req:
        def __init__(self, key: str) -> None:
            self.headers = {"authorization": f"Bearer {key}"}
            self.app = type(
                "A",
                (),
                {
                    "state": type(
                        "S",
                        (),
                        {
                            "settings": replace(
                                Settings(), api_keys=("sk-live-aaaa", "sk-live-bbbb")
                            )
                        },
                    )()
                },
            )()

    a, b = authorize(Req("sk-live-aaaa")), authorize(Req("sk-live-bbbb"))  # type: ignore[arg-type]
    assert isinstance(a, str) and isinstance(b, str)
    assert a != b
    assert "sk-live" not in a, "a raw token prefix must never be the scope"


def test_cache_entry_of_one_key_is_invisible_to_a_prefix_sibling() -> None:
    cascade = CountingCascade()
    client = make_client(("sk-live-aaaa", "sk-live-bbbb"), cascade)
    assert post(client, "sk-live-aaaa").status_code == 200  # type: ignore[attr-defined]
    assert post(client, "sk-live-aaaa").status_code == 200  # type: ignore[attr-defined]
    assert cascade.calls == 1, "same key: second request is a cache hit"
    assert post(client, "sk-live-bbbb").status_code == 200  # type: ignore[attr-defined]
    assert cascade.calls == 2, "a different key must miss, even with a shared prefix"
