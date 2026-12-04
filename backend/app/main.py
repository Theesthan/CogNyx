"""App construction and wiring (U0 frozen).

This file includes routers and builds dependencies. It holds no request logic, so the
three tracks never need to edit it and never conflict here.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from app.analytics.ledger import Ledger
from app.api import admin, chat, health
from app.cache import NoOpCache
from app.cascade import StrongOnlyCascade
from app.config import REPO_ROOT, Settings, load_manifest, load_settings
from app.providers.base import ProviderAdapter
from app.providers.replay import ReplayAdapter
from app.router import DirectStrongRouter

FIXTURE_DIR = REPO_ROOT / "data" / "fixtures"


def build_provider(settings: Settings) -> tuple[ProviderAdapter, str]:
    """Returns the strong provider and its name.

    Replay is the default so a fresh clone and CI never touch a model. Live mode is
    opt-in and labeled everywhere it appears.
    """
    if settings.execution_mode == "replay":
        adapter = ReplayAdapter()
        if FIXTURE_DIR.exists():
            adapter.load_dir(FIXTURE_DIR)
        return adapter, "replay"
    from app.providers.claude_cli import ClaudeCliAdapter

    return ClaudeCliAdapter(), "claude_cli"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    manifest = load_manifest()

    app = FastAPI(title="CogNyx", version="0.1.0", docs_url="/docs")
    provider, provider_name = build_provider(settings)

    app.state.settings = settings
    app.state.manifest = manifest
    app.state.provider_name = provider_name
    app.state.model_revision = str(manifest.get("model_revision", "cli-unversioned"))
    app.state.strong_provider = provider
    app.state.small_provider = provider
    app.state.ledger = Ledger(path=settings.ledger_path)
    app.state.cache = NoOpCache()
    app.state.router = DirectStrongRouter()
    app.state.cascade = StrongOnlyCascade(strong=provider)

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(admin.router)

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
