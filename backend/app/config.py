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

    @property
    def model_aliases(self) -> tuple[str, ...]:
        return (MODEL_ALIAS, self.small_model, self.strong_model)


def _env_mode() -> ExecutionMode:
    raw = os.environ.get("COGNYX_EXECUTION_MODE", "replay").strip().lower()
    if raw not in {"live", "replay"}:
        msg = f"COGNYX_EXECUTION_MODE must be live or replay, got {raw!r}"
        raise ValueError(msg)
    return "live" if raw == "live" else "replay"


def load_settings() -> Settings:
    keys = tuple(k for k in os.environ.get("COGNYX_API_KEYS", "").split(",") if k)
    return Settings(
        execution_mode=_env_mode(),
        small_model=os.environ.get("COGNYX_SMALL_MODEL", DEFAULT_SMALL_MODEL),
        strong_model=os.environ.get("COGNYX_STRONG_MODEL", DEFAULT_STRONG_MODEL),
        ledger_path=os.environ.get("COGNYX_LEDGER_PATH", ":memory:"),
        api_keys=keys,
    )


def load_manifest() -> dict[str, object]:
    """The run manifest. Absent in a fresh clone, which is not fatal in replay mode."""
    if not MANIFEST_PATH.exists():
        return {}
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        loaded: dict[str, object] = json.load(fh)
        return loaded
