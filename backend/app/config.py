"""Runtime settings. Secrets come from the environment, never from a request."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from app.schemas import ExecutionMode

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "manifests" / "run.json"

DEFAULT_SMALL_MODEL = "claude-haiku-5-5"
DEFAULT_STRONG_MODEL = "claude-sonnet-5-5"
MODEL_ALIAS = "cognyx-auto"


@dataclass(frozen=True)
class Settings:
    execution_mode: ExecutionMode = "replay"
    small_model: str = DEFAULT_SMALL_MODEL
    strong_model: str = DEFAULT_STRONG_MODEL
    price_table_version: str = "2026-12-04"
    policy_version: str = "u0"
    ledger_path: str = ":memory:"
    request_deadline_s: float = 120.0
    max_body_bytes: int = 256_000
    api_keys: tuple[str, ...] = field(default_factory=tuple)
    # Every scope, admin included. Separate from api_keys because a bare key list must never
    # grant admin by accident, and /metrics plus the all-tenants dashboard view need it.
    admin_api_keys: tuple[str, ...] = field(default_factory=tuple)
    max_context_chars: int = 100_000
    max_output_tokens: int = 4_096
    requests_per_minute: int = 6_000
    tokens_per_minute: int = 4_000_000
    # None means no cap, which is a policy choice, not an oversight: set a number to enforce
    # one. Every tenant gets its own account at this cap.
    tenant_budget_usd: float | None = None
    # A reservation must never be smaller than the real spend, so it must include the harness
    # preamble the provider will add. ADR 0001 measured 16,253 to 27,199 input tokens per
    # Claude CLI call, so live mode reserves against the high end. Replay adds no preamble.
    harness_overhead_reserve_tokens: int = 0

    @property
    def model_aliases(self) -> tuple[str, ...]:
        return (MODEL_ALIAS, self.small_model, self.strong_model)


def _env_mode() -> ExecutionMode:
    raw = os.environ.get("COGNYX_EXECUTION_MODE", "replay").strip().lower()
    if raw not in {"live", "replay"}:
        msg = f"COGNYX_EXECUTION_MODE must be live or replay, got {raw!r}"
        raise ValueError(msg)
    return "live" if raw == "live" else "replay"


_BUDGET_VAR = "COGNYX_TENANT_BUDGET_USD"


def load_settings() -> Settings:
    keys = tuple(k for k in os.environ.get("COGNYX_API_KEYS", "").split(",") if k)
    admin = tuple(k for k in os.environ.get("COGNYX_ADMIN_API_KEYS", "").split(",") if k)
    mode = _env_mode()
    return Settings(
        execution_mode=mode,
        small_model=os.environ.get("COGNYX_SMALL_MODEL", DEFAULT_SMALL_MODEL),
        strong_model=os.environ.get("COGNYX_STRONG_MODEL", DEFAULT_STRONG_MODEL),
        ledger_path=os.environ.get("COGNYX_LEDGER_PATH", ":memory:"),
        api_keys=keys,
        admin_api_keys=admin,
        requests_per_minute=int(os.environ.get("COGNYX_RPM", "6000")),
        tokens_per_minute=int(os.environ.get("COGNYX_TPM", "4000000")),
        tenant_budget_usd=(float(budget) if (budget := os.environ.get(_BUDGET_VAR)) else None),
        harness_overhead_reserve_tokens=(28_000 if mode == "live" else 0),
    )


def load_manifest() -> dict[str, object]:
    """The run manifest. Absent in a fresh clone, which is not fatal in replay mode."""
    if not MANIFEST_PATH.exists():
        return {}
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        loaded: dict[str, object] = json.load(fh)
        return loaded
