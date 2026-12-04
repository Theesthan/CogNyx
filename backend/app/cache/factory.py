"""Build the cache the request path uses, from settings and the environment.

`app.main` is frozen and constructs the no-op cache, so wiring this in is one line there:

    app.state.cache = build_cache_from_env(settings, app.state.model_revision)

Until that line exists the gateway behaves exactly as U0 did (every lookup misses).

Environment (all optional; the default is OFF, which is the conservative choice):

    COGNYX_CACHE            off | exact | semantic     (default off)
    COGNYX_CACHE_TTL_S      entry lifetime in seconds  (default 3600)
    COGNYX_CACHE_MAX_ENTRIES / COGNYX_CACHE_MAX_PER_TENANT
    COGNYX_SEMANTIC_TENANTS comma separated tenant scopes that opted in to semantic reuse
    COGNYX_SEMANTIC_TASKS   JSON object {task_id: "fixed system prompt text"}: the allowlist
    COGNYX_NLI              model (default) | fallback   (fallback is NOT an NLI model)

`semantic` is an explicitly selected mode, so missing model files fail startup loudly
instead of silently degrading to something weaker.
"""

from __future__ import annotations

import json
import logging
import os

from app.cache import CacheBackend, NoOpCache
from app.cache.exact import ExactCache
from app.cache.keys import CacheContext, text_digest
from app.cache.layered import LayeredCache
from app.config import MODEL_ALIAS, Settings

log = logging.getLogger("cognyx.cache")


def cache_context(settings: Settings, model_revision: str) -> CacheContext:
    """What each alias resolves to right now. The auto alias resolves to the configured
    small and strong pair, so changing either model changes every key."""
    resolved = {
        MODEL_ALIAS: f"{settings.small_model}|{settings.strong_model}",
        settings.small_model: settings.small_model,
        settings.strong_model: settings.strong_model,
    }
    return CacheContext(
        policy_version=settings.policy_version,
        model_revision=model_revision,
        resolved_models=CacheContext.pairs(resolved),
        execution_mode=settings.execution_mode,
    )


def build_cache(
    settings: Settings,
    model_revision: str,
    *,
    semantic_tenants: frozenset[str] = frozenset(),
    semantic_tasks: dict[str, str] | None = None,
    use_fallback_nli: bool = False,
    ttl_s: float = 3600.0,
    max_entries: int = 1024,
    max_per_tenant: int = 256,
) -> LayeredCache:
    ctx = cache_context(settings, model_revision)
    exact = ExactCache(ctx, ttl_s=ttl_s, max_entries=max_entries, max_per_tenant=max_per_tenant)
    if not semantic_tenants:
        return LayeredCache(exact, None)
    # Imported here so exact-only deployments never import onnxruntime.
    from app.cache.embed import OnnxEmbedder
    from app.cache.models import models_present, verify
    from app.cache.nli import ExactTextFallbackScorer, NliScorer, OnnxNliScorer
    from app.cache.semantic import SemanticCache, SemanticPolicy

    if not models_present():
        msg = "COGNYX_CACHE=semantic needs the pinned ONNX models: run `python -m app.cache.models`"
        raise RuntimeError(msg)
    problems = verify()
    if problems:
        msg = f"pinned model files failed verification: {problems}"
        raise RuntimeError(msg)
    scorer: NliScorer = ExactTextFallbackScorer() if use_fallback_nli else OnnxNliScorer()
    if use_fallback_nli:
        log.warning("semantic cache is using the NOT-NLI exact-text fallback scorer")
    tasks = {text_digest(prompt): task for task, prompt in (semantic_tasks or {}).items()}
    policy = SemanticPolicy(opted_in_tenants=semantic_tenants, tasks=tasks, ttl_s=ttl_s)
    return LayeredCache(exact, SemanticCache(ctx, OnnxEmbedder(), scorer, policy))


def build_cache_from_env(settings: Settings, model_revision: str) -> CacheBackend | LayeredCache:
    mode = os.environ.get("COGNYX_CACHE", "off").strip().lower()
    if mode not in {"off", "exact", "semantic"}:
        msg = f"COGNYX_CACHE must be off, exact or semantic, got {mode!r}"
        raise ValueError(msg)
    if mode == "off":
        return NoOpCache()
    tenants: frozenset[str] = frozenset()
    tasks: dict[str, str] = {}
    if mode == "semantic":
        raw = os.environ.get("COGNYX_SEMANTIC_TENANTS", "")
        tenants = frozenset(t for t in raw.split(",") if t)
        tasks = json.loads(os.environ.get("COGNYX_SEMANTIC_TASKS", "{}"))
        if not tenants or not tasks:
            msg = "semantic mode needs COGNYX_SEMANTIC_TENANTS and COGNYX_SEMANTIC_TASKS (opt-in)"
            raise RuntimeError(msg)
    return build_cache(
        settings,
        model_revision,
        semantic_tenants=tenants,
        semantic_tasks=tasks,
        use_fallback_nli=os.environ.get("COGNYX_NLI", "model").strip().lower() == "fallback",
        ttl_s=float(os.environ.get("COGNYX_CACHE_TTL_S", "3600")),
        max_entries=int(os.environ.get("COGNYX_CACHE_MAX_ENTRIES", "1024")),
        max_per_tenant=int(os.environ.get("COGNYX_CACHE_MAX_PER_TENANT", "256")),
    )
