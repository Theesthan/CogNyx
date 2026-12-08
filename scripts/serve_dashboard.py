"""Serve the static dashboard next to the real gateway app for local development.

The app mounts the Vite build `frontend/dist/` at /dashboard itself; this script runs that app
in a throwaway replay process, optionally seeded, so the dashboard can be checked on its own.

--seed real       send real requests through the replay gateway so the ledger holds genuine
                  rows with measured gateway durations (execution_mode=replay).
--seed synthetic  as above, plus hand-written cascade rows (provider=demo-synthetic) so the
                  inspector's draft/escalation visuals can be reviewed. These are NOT
                  measurements. They are labeled replay and carry usage_source=fixture.

Run from backend/:  uv run python ../scripts/serve_dashboard.py --seed real
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

import uvicorn  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.analytics.reports import DEFAULT_PRICE_TABLE  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.providers.base import ProviderRequest  # noqa: E402
from app.schemas import AttemptRecord  # noqa: E402


def seed_real(app: object, count: int) -> int:
    # The app wraps its provider in a GuardedProvider; replay entries are recorded on the
    # adapter underneath, and the request still goes through the guard.
    provider = app.state.strong_provider._inner  # type: ignore[attr-defined]
    revision = app.state.model_revision  # type: ignore[attr-defined]
    strong = app.state.settings.strong_model  # type: ignore[attr-defined]
    client = TestClient(app)
    sent = 0
    for i in range(count + 2):
        content = f"dashboard demo prompt {i}"
        if i < count:  # the last two have no replay entry: real replay_miss errors
            provider.record(
                ProviderRequest(
                    strong,
                    revision,
                    [{"role": "user", "content": content}],
                    0.0,
                    1.0,
                    None,
                    None,
                    None,
                ),
                text=f"demo answer {i}",
                input_tokens=12 + i,
                output_tokens=4,
            )
        client.post(
            "/v1/chat/completions",
            json={"model": "cognyx-auto", "messages": [{"role": "user", "content": content}]},
        )
        sent += 1
    return sent


def seed_synthetic(app: object) -> int:
    ledger = app.state.ledger  # type: ignore[attr-defined]
    now = time.time()
    plan = [
        ("small_accepted", [("small_draft", "claude-haiku-5-5", "ok", 0.0, 0.9)]),
        ("small_accepted", [("small_draft", "claude-haiku-5-5", "ok", 0.0, 1.1)]),
        (
            "escalated",
            [
                ("small_draft", "claude-haiku-5-5", "rejected", 0.0, 0.8),
                ("strong_escalated", "claude-sonnet-5-5", "ok", 0.85, 2.6),
            ],
        ),
        ("cache", [("cache_exact", "cache", "ok", 0.0, 0.01)]),
        (
            "timeout",
            [
                ("small_draft", "claude-haiku-5-5", "rejected", 0.0, 0.7),
                ("strong_escalated", "claude-sonnet-5-5", "timeout", 0.75, 4.0),
            ],
        ),
    ]
    n = 0
    for k, (_, attempts) in enumerate(plan):
        rid = f"req_demo_synth_{k}"
        base = now - 60 + k
        for role, model, status, off, end in attempts:
            ledger.write_attempt(
                AttemptRecord(
                    attempt_id=f"att_{uuid.uuid4().hex[:12]}",
                    request_id=rid,
                    tenant_scope="local",
                    mode="replay",
                    role=role,
                    model_id=model,
                    provider="demo-synthetic",
                    input_tokens=None if role.startswith("cache") else 40,
                    output_tokens=None if role.startswith("cache") else 12,
                    harness_overhead_tokens=0,
                    usage_source="fixture",
                    price_table_version=DEFAULT_PRICE_TABLE.version,
                    actual_or_estimated="estimated",
                    cost_usd=None,
                    started=base + off,
                    finished=base + end,
                    status=status,
                )
            )
            n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8801)
    p.add_argument("--seed", choices=("none", "real", "synthetic"), default="none")
    args = p.parse_args()

    app = create_app(Settings(execution_mode="replay"))
    if args.seed in ("real", "synthetic"):
        print(f"seeded {seed_real(app, 10)} real replay requests (gateway path, no model)")
    if args.seed == "synthetic":
        print(f"seeded {seed_synthetic(app)} SYNTHETIC rows: demo only, not measurements")
    print(f"dashboard: http://{args.host}:{args.port}/dashboard/  (replay mode, loopback)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
