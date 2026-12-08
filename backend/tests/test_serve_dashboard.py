"""scripts/serve_dashboard.py: the dev seed must drive the real gateway path.

The strong provider on app.state is wrapped (breaker, admission, deadline), so the seed has
to record replay entries on the adapter underneath. In-memory ledger; no model, no network.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.main import create_app

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "serve_dashboard.py"


@pytest.fixture(scope="module")
def sd() -> Any:
    spec = importlib.util.spec_from_file_location("serve_dashboard", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_seed_real_sends_requests_through_the_replay_gateway(sd: Any) -> None:
    app = create_app(Settings(execution_mode="replay", api_keys=()))
    sent = sd.seed_real(app, 2)
    rows = app.state.ledger.all_attempts()
    assert sent == 4
    assert {r.mode for r in rows} == {"replay"}
    statuses = sorted(r.status for r in rows)
    # Two recorded replay entries answer; the two unrecorded ones are explicit misses.
    assert statuses.count("ok") == 2
    assert len(rows) >= 4
