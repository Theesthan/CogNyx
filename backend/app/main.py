"""App construction and wiring.

Frozen for the duration of the three parallel tracks so they could never conflict here, and
unfrozen deliberately at merge time to connect what they shipped standalone (see
docs/runbook.md section 6 and docs/MERGE-NOTES.md section 4). It still holds no request
logic: it only builds dependencies and includes routers.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from app.analytics.cache_diagnostics import CacheObservation, CacheObservationStore
from app.analytics.ledger import Ledger
from app.analytics.metrics import Metrics, Tracing
from app.api import admin, chat, health
from app.auth import KeyStore
from app.cache.factory import build_cache_from_env
from app.cascade.engine import CascadeConfig, VerifiedCascade
from app.cascade.judge import DeterministicJudge
from app.config import REPO_ROOT, Settings, load_manifest, load_settings
from app.policies import BudgetGuard, Limits, RateLimiter, RequestPolicy, UpstreamAllowlist
from app.providers.base import ProviderAdapter
from app.providers.replay import ReplayAdapter
from app.reliability import AdmissionController, CircuitBreaker, GuardedProvider, RetryPolicy
from app.router.policy import PolicyConfig, RoutingPolicy

FIXTURE_DIR = REPO_ROOT / "data" / "fixtures"
# The dashboard is the Vite build output; without a build there is no /dashboard mount.
FRONTEND_DIR = REPO_ROOT / "frontend" / "dist"
HASHED_ASSET_DIR = "assets"
IMMUTABLE_CACHE = "public, max-age=31536000, immutable"

# One provider, guarded. No fallback provider: a provider outage must never demote a request
# to an unverified weaker model (PRD section 4), so the breaker opens and the client gets a
# typed 503 instead.
MAX_CONCURRENCY = 8
MAX_QUEUE = 64


def build_provider(
    settings: Settings, on_observation: Callable[[CacheObservation], None] | None = None
) -> tuple[ProviderAdapter, str]:
    """Returns the strong provider and its name.

    Replay is the default so a fresh clone and the tests never touch a model. Live mode is
    opt-in and labeled everywhere it appears.
    """
    if settings.execution_mode == "replay":
        adapter = ReplayAdapter()
        if FIXTURE_DIR.exists():
            adapter.load_dir(FIXTURE_DIR)
        return adapter, "replay"
    if settings.provider == "openai_compatible":
        return _openai_provider(settings, on_observation), "openai_compatible"
    from app.providers.claude_cli import ClaudeCliAdapter

    return ClaudeCliAdapter(), "claude_cli"


def _openai_provider(
    settings: Settings, on_observation: Callable[[CacheObservation], None] | None = None
) -> ProviderAdapter:
    """Any OpenAI-shaped /v1/chat/completions, selected by NAME from the allowlist.

    A missing key fails here rather than falling back to another provider: silently
    answering from a model the operator did not configure is worse than not starting.
    """
    from app.providers.openai_compatible import OpenAiCompatibleAdapter

    if not settings.upstream_api_key:
        msg = "COGNYX_UPSTREAM_API_KEY is required when COGNYX_PROVIDER=openai_compatible"
        raise ValueError(msg)
    if not settings.upstream:
        msg = "COGNYX_UPSTREAM must name one of COGNYX_UPSTREAMS"
        raise ValueError(msg)
    return OpenAiCompatibleAdapter(
        upstream=settings.upstream,
        allowlist=UpstreamAllowlist(dict(settings.upstreams)),
        api_key=settings.upstream_api_key,
        on_observation=on_observation,
    )


class _DashboardStatic(StaticFiles):
    """Serve the Vite build: `assets/` is immutable, everything else is `no-cache`.

    With only an ETag and no Cache-Control, a browser caches modules heuristically and may
    never revalidate: measured here, an edited module stayed stale across a hard reload and
    a fresh tab. So index.html and every other file are `no-cache` (a 304 is still allowed,
    a silent reuse is not). Vite names each bundle under `assets/` by its content hash, so a
    changed bundle is a new URL and the old one may be cached for a year.
    """

    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        hashed = Path(self.get_path(scope)).parts[:1] == (HASHED_ASSET_DIR,)
        response.headers["cache-control"] = IMMUTABLE_CACHE if hashed else "no-cache"
        return response


def build_router(settings: Settings) -> RoutingPolicy:
    """The conservative P0 policy (PRD section 8): a FIXED small route, not a learned one.

    No trained router exists (the pilot had insufficient label variance), and presenting a
    hard-coded decision as a learned one would be a fabricated number. The policy still
    refuses to draft a task no validator can check, so fixing the route widens what is
    ATTEMPTED, never what is accepted.
    """
    return RoutingPolicy(PolicyConfig(mode="fixed", fixed_route="small"))


def build_cascade(provider: ProviderAdapter, settings: Settings) -> VerifiedCascade:
    """The buffered verified cascade (J04), on the request path.

    One provider serves both roles: the model is chosen per request by model_id. A draft is
    buffered in full and must pass the hard validators and the judge before it is served; a
    rejected draft is discarded, never served because the strong model then failed.
    """
    return VerifiedCascade(
        small=provider,
        strong=provider,
        judge=DeterministicJudge(),
        config=CascadeConfig(
            small_model_id=settings.small_model,
            strong_model_id=settings.strong_model,
        ),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    manifest = load_manifest()

    app = FastAPI(title="CogNyx", version="0.1.0", docs_url="/docs")
    # Built BEFORE the provider, because the provider is handed its sink.
    observations = CacheObservationStore(
        maxlen=settings.cache_diagnostics_max,
        enabled=settings.cache_diagnostics,
        head_chars=settings.cache_diagnostics_head_chars,
    )
    provider, provider_name = build_provider(settings, on_observation=observations.record)
    app.state.cache_observations = observations

    app.state.settings = settings
    app.state.manifest = manifest
    app.state.provider_name = provider_name
    app.state.model_revision = str(manifest.get("model_revision", "cli-unversioned"))
    guarded = GuardedProvider(
        provider,
        breaker=CircuitBreaker(failure_threshold=5, recovery_s=30.0),
        admission=AdmissionController(max_concurrency=MAX_CONCURRENCY, max_queue=MAX_QUEUE),
        retry=RetryPolicy(max_attempts=1),
    )
    app.state.strong_provider = guarded
    app.state.small_provider = guarded
    app.state.key_store = KeyStore.from_plain_keys(settings.api_keys, settings.admin_api_keys)
    app.state.ledger = Ledger(path=settings.ledger_path)
    app.state.cache = build_cache_from_env(settings, app.state.model_revision)
    app.state.router = build_router(settings)
    app.state.cascade = build_cascade(guarded, settings)

    app.state.admission = RequestPolicy(
        limits=Limits(
            max_body_bytes=settings.max_body_bytes,
            max_context_chars=settings.max_context_chars,
            max_output_tokens=settings.max_output_tokens,
        ),
        rate=RateLimiter(
            requests_per_minute=settings.requests_per_minute,
            tokens_per_minute=settings.tokens_per_minute,
        ),
    )
    # No cap configured means no cap: a policy choice, stated, not a silent zero.
    app.state.budgets = (
        BudgetGuard({}, default_cap_usd=settings.tenant_budget_usd)
        if settings.tenant_budget_usd is not None
        else None
    )

    # Metrics does no I/O (in-memory counters under a lock), so the request path records
    # into it directly. analytics.TelemetryPipeline is the bounded buffer for an exporter
    # that DOES do I/O; it is deliberately not on the request path, and nothing here starts a
    # worker thread per app.
    app.state.telemetry_metrics = Metrics()
    app.state.tracing = Tracing()

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(admin.router)
    if FRONTEND_DIR.is_dir():
        app.mount(
            "/dashboard", _DashboardStatic(directory=FRONTEND_DIR, html=True), name="dashboard"
        )

    @app.get("/v1/models")
    async def list_models() -> dict[str, object]:
        """Aliases only. No endpoint, key or provider detail leaves this handler."""
        return {
            "object": "list",
            "data": [
                {"id": alias, "object": "model", "owned_by": "cognyx"}
                for alias in settings.model_aliases
            ],
        }

    return app


app = create_app()


def fixture_dir() -> Path:
    return FIXTURE_DIR
