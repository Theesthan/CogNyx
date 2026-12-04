"""Canonical cache keys (J02).

The exact key is a SHA-256 over a canonical JSON serialization that includes every input
that can change an answer: tenant and authorization scope, the full ordered messages (roles
and contents, whitespace and Unicode form preserved byte for byte), the system prompt
version, the model alias AND the model it resolves to, the model revision, the policy
version, the execution mode, generation parameters, the output schema, tool definitions,
locale and the freshness epoch. Two requests that differ in any of these can never share a
key, and a different tenant can never produce the same key (tenant is inside the hash).

Nothing is normalized. A cache that treats "a  b" and "a b" as the same request is making a
claim about meaning, which only the guarded semantic path may make.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

from app.schemas import ChatCompletionRequest, ExecutionMode

KEY_FORMAT_VERSION = 1
DEFAULT_LOCALE = "und"


def canonical_json(obj: object) -> str:
    """Deterministic JSON: sorted keys, no whitespace, no ASCII escaping (so the bytes
    that are hashed are the characters the client sent)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class CacheContext:
    """Server-side facts that are part of every key and never come from the request."""

    policy_version: str
    model_revision: str
    resolved_models: tuple[tuple[str, str], ...]
    execution_mode: ExecutionMode = "replay"
    system_prompt_version: str = "sys-v1"
    freshness_epoch: str = "0"

    def resolve(self, alias: str) -> str:
        """The model(s) an alias currently means. An alias this cache was not told about
        resolves to a marker the guard refuses to cache, never to a guess."""
        for known, resolved in self.resolved_models:
            if known == alias:
                return resolved
        return f"unresolved:{alias}"

    @staticmethod
    def pairs(mapping: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(mapping.items()))


@dataclass(frozen=True)
class CacheInput:
    """Everything the cache needs to decide on eligibility, key and partition."""

    tenant_scope: str
    messages: tuple[tuple[str, str], ...]
    system_version: str
    alias: str
    resolved_model: str
    model_revision: str
    policy_version: str
    execution_mode: str
    temperature: float
    top_p: float
    max_tokens: int | None
    stop: tuple[str, ...] | None
    response_format: str | None
    tools: str | None
    locale: str
    epoch: str


def build_input(
    request: ChatCompletionRequest,
    tenant_scope: str,
    ctx: CacheContext,
    *,
    locale: str = DEFAULT_LOCALE,
    tools: object | None = None,
) -> CacheInput:
    """Project a validated request plus server context onto the cache's view of it.

    `tools` exists because the key must cover tool definitions "where applicable", even
    though the P0 request schema rejects tools: a caller that carries tools gets a key that
    differs, and the guard bypasses it.
    """
    stop = [request.stop] if isinstance(request.stop, str) else request.stop
    fmt = request.response_format.model_dump(exclude_none=True) if request.response_format else None
    return CacheInput(
        tenant_scope=tenant_scope,
        messages=tuple((m.role, m.content) for m in request.messages),
        system_version=ctx.system_prompt_version,
        alias=request.model,
        resolved_model=ctx.resolve(request.model),
        model_revision=ctx.model_revision,
        policy_version=ctx.policy_version,
        execution_mode=ctx.execution_mode,
        temperature=float(request.temperature),
        top_p=float(request.top_p),
        max_tokens=request.max_completion_tokens,
        stop=tuple(stop) if stop else None,
        response_format=canonical_json(fmt) if fmt is not None else None,
        tools=canonical_json(tools) if tools is not None else None,
        locale=locale,
        epoch=ctx.freshness_epoch,
    )


def _settings_part(inp: CacheInput) -> dict[str, object]:
    """Everything except the messages: the 'where and how' of a request."""
    return {
        "v": KEY_FORMAT_VERSION,
        "tenant": inp.tenant_scope,
        "system_version": inp.system_version,
        "alias": inp.alias,
        "resolved_model": inp.resolved_model,
        "model_revision": inp.model_revision,
        "policy_version": inp.policy_version,
        "execution_mode": inp.execution_mode,
        "temperature": inp.temperature,
        "top_p": inp.top_p,
        "max_tokens": inp.max_tokens,
        "stop": list(inp.stop) if inp.stop is not None else None,
        "response_format": inp.response_format,
        "tools": inp.tools,
        "locale": inp.locale,
        "epoch": inp.epoch,
    }


def _digest(obj: object) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def exact_key(inp: CacheInput) -> str:
    payload = _settings_part(inp)
    payload["messages"] = [[role, content] for role, content in inp.messages]
    return _digest(payload)


def partition_digest(inp: CacheInput, task: str) -> str:
    """The hard filter for semantic candidates: everything that must match EXACTLY before
    two different texts may even be compared. Messages are excluded on purpose, but the
    system prompt text is included, so a changed system prompt is a different partition."""
    payload = _settings_part(inp)
    payload["task"] = task
    payload["system_text"] = system_text(inp)
    return _digest(payload)


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def system_text(inp: CacheInput) -> str:
    return "\n".join(c for r, c in inp.messages if r == "system")


def user_text(inp: CacheInput) -> str:
    return "\n".join(c for r, c in inp.messages if r == "user")


def all_text(inp: CacheInput) -> str:
    return "\n".join(c for _, c in inp.messages)
