"""Replay-mode load harness (PRD section 6: replay load measures gateway overhead).

What this measures: the gateway's own overhead (auth, validation, routing, the guarded
provider, the ledger write, response serialization) with a replay provider that answers
instantly. It runs the real FastAPI app in-process through httpx's ASGI transport, so there
is no socket or HTTP parsing in the numbers.

What this does NOT measure: model latency, TTFT, or live end-to-end latency. In live mode
those are dominated by roughly 21 s of Claude CLI process boot (ADR 0001) and are never
published as gateway latency. Replay entries are generated here, per request, and labeled
replay: no model is involved.

Run from backend/:  uv run python ../scripts/load_test.py
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import platform
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.analytics.stats import quantile_summary  # noqa: E402
from app.cascade import StrongOnlyCascade  # noqa: E402
from app.config import Settings, load_manifest  # noqa: E402
from app.main import create_app  # noqa: E402
from app.providers.base import ProviderRequest  # noqa: E402
from app.providers.replay import ReplayAdapter  # noqa: E402
from app.reliability import (  # noqa: E402
    AdmissionController,
    CircuitBreaker,
    GuardedProvider,
    RetryPolicy,
)

LEVELS = (1, 10, 25, 50)
KEYS = ("load-key-tenant-one-0001", "load-key-tenant-two-0002")
MAX_CONCURRENCY = 8
MAX_QUEUE = 64
WARMUP = 20


def peak_working_set_bytes() -> int | None:
    """Peak working set of THIS process so far (monotonic). Windows API, else getrusage."""
    if sys.platform == "win32":

        class Counters(ctypes.Structure):
            _fields_ = [  # noqa: RUF012
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return int(c.PeakWorkingSetSize) if ok else None
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except ImportError:
        return None


def use_auth_py_scopes() -> None:
    """Project the merged state: route chat.py's authorize() through app.auth. This patches
    the module attribute at runtime in this harness only; chat.py itself is untouched."""
    from app.api import chat
    from app.auth import AuthError, KeyStore

    store = KeyStore()
    for i, key in enumerate(KEYS):
        store.add(key, tenant=f"load{i}", scopes={"chat", "traces", "metrics"})

    def authorize(request: Any) -> Any:
        try:
            return store.authenticate(request.headers.get("authorization"), "chat").tenant_scope
        except AuthError as exc:
            return exc.to_response()

    chat.authorize = authorize


def build_app(total_requests: int) -> tuple[Any, GuardedProvider]:
    settings = Settings(execution_mode="replay", api_keys=KEYS)
    app = create_app(settings)
    replay = ReplayAdapter()
    revision = app.state.model_revision
    for i in range(total_requests):
        replay.record(
            ProviderRequest(
                model_id=settings.strong_model,
                model_revision=revision,
                messages=[{"role": "user", "content": f"load prompt {i}"}],
                temperature=0.0,
                top_p=1.0,
                max_output_tokens=None,
                stop=None,
                response_format=None,
            ),
            text=f"answer {i}",
            input_tokens=12,
            output_tokens=4,
        )
    guarded = GuardedProvider(
        replay,
        breaker=CircuitBreaker(failure_threshold=5, recovery_s=30.0),
        admission=AdmissionController(max_concurrency=MAX_CONCURRENCY, max_queue=MAX_QUEUE),
        retry=RetryPolicy(max_attempts=1),
    )
    app.state.cascade = StrongOnlyCascade(strong=guarded)  # type: ignore[arg-type]
    return app, guarded


async def run_level(
    client: httpx.AsyncClient, concurrency: int, n: int, start_index: int, tag: str
) -> dict[str, Any]:
    gate = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    statuses: dict[int, int] = {}
    sent: dict[str, int] = {}  # request_id -> key index

    async def one(i: int) -> None:
        idx = start_index + i
        key_index = i % len(KEYS)
        rid = f"lt_{tag}_{i}"
        sent[rid] = key_index
        body = {
            "model": "cognyx-auto",
            "messages": [{"role": "user", "content": f"load prompt {idx}"}],
        }
        async with gate:
            t0 = time.perf_counter()
            resp = await client.post(
                "/v1/chat/completions",
                json=body,
                headers={"authorization": f"Bearer {KEYS[key_index]}", "x-request-id": rid},
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
        statuses[resp.status_code] = statuses.get(resp.status_code, 0) + 1

    wall0 = time.perf_counter()
    await asyncio.gather(*(one(i) for i in range(n)))
    wall = time.perf_counter() - wall0
    ok = statuses.get(200, 0)
    q = quantile_summary(latencies)
    return {
        "concurrency": concurrency,
        "n": n,
        "ok": ok,
        "error_rate": (n - ok) / n,
        "status_counts": {str(k): v for k, v in sorted(statuses.items())},
        "latency_ms": {
            "p50": q.p50,
            "p95": q.p95,
            "p99": q.p99,
            "p99_descriptive_only": q.descriptive_only,
        },
        "rps": n / wall,
        "wall_s": wall,
        "peak_working_set_mb_so_far": (peak_working_set_bytes() or 0) / 1e6 or None,
        "_sent": sent,
    }


def isolation_leaks(app: Any, sent: dict[str, int]) -> tuple[int, int]:
    """Every request must have left ledger rows, all under ONE tenant scope per key, and the
    two keys must never share a scope. Returns (leaks, requests_without_rows)."""
    scopes_by_key: dict[int, set[str]] = {}
    missing = 0
    for rid, key_index in sent.items():
        rows = app.state.ledger.attempts_for(rid)
        if not rows:
            missing += 1
            continue
        scopes_by_key.setdefault(key_index, set()).update(r.tenant_scope for r in rows)
    leaks = sum(len(s) - 1 for s in scopes_by_key.values() if len(s) > 1)
    all_scopes = [s for scopes in scopes_by_key.values() for s in scopes]
    leaks += len(all_scopes) - len(set(all_scopes))  # two keys sharing a scope
    return leaks, missing


async def main_async(n_per_level: int, auth: str) -> dict[str, Any]:
    if auth == "auth_py":
        use_auth_py_scopes()
    total = WARMUP + n_per_level * len(LEVELS)
    app, guarded = build_app(total)
    transport = httpx.ASGITransport(app=app)
    levels: dict[str, Any] = {}
    cursor = 0
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        await run_level(client, 1, WARMUP, cursor, "warm")
        cursor += WARMUP
        for level in LEVELS:
            res = await run_level(client, level, n_per_level, cursor, f"c{level}")
            cursor += n_per_level
            leaks, missing = isolation_leaks(app, res.pop("_sent"))
            stats = guarded.stats()
            res.update(
                isolation_leaks=leaks,
                requests_without_ledger_rows=missing,
                queue_bounded=int(stats["peak_queue_depth"]) <= MAX_QUEUE,
                peak_queue_depth_so_far=stats["peak_queue_depth"],
                shed_total_so_far=stats["shed_total"],
            )
            levels[str(level)] = res
    manifest = load_manifest()
    return {
        "mode": "replay",
        "auth_scope_scheme": (
            "app.auth tenant scopes (projection of the merged state)"
            if auth == "auth_py"
            else "as shipped: chat.authorize() scope is key:<first 8 chars of the token>"
        ),
        "what_this_measures": (
            "gateway overhead only, in-process via the ASGI transport, replay provider with "
            "zero provider latency. Not model latency, TTFT or live end-to-end latency."
        ),
        "hardware": {
            "stated": manifest.get("hardware"),
            "measured_os": platform.platform(),
            "measured_cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "note": "Intel i5-1235U, 10 cores, 15.7 GB RAM, Windows 11 per the run manifest",
        },
        "config": {
            "requests_per_level": n_per_level,
            "warmup_requests": WARMUP,
            "provider_max_concurrency": MAX_CONCURRENCY,
            "provider_max_queue": MAX_QUEUE,
            "tenants": len(KEYS),
        },
        "levels": levels,
        "caveats": [
            "p99 on fewer than 1000 samples is descriptive only.",
            "peak memory is the whole harness process (client + app), monotonic across levels.",
            "concurrency interleaves at awaits on one event loop; the replay provider never blocks.",
        ],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _mb(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=int, default=400, help="requests per concurrency level")
    p.add_argument("--out", default=str(REPO / "reports" / "load_test.json"))
    p.add_argument("--auth", choices=("u0", "auth_py"), default="u0")
    args = p.parse_args(argv)
    result = asyncio.run(main_async(args.requests, args.auth))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"mode=replay  (gateway overhead only)  n/level={args.requests}")
    print("conc |    n | err% |   p50ms |   p95ms |   p99ms* |     rps | leaks | peakMB")
    for k, r in result["levels"].items():
        lat = r["latency_ms"]
        print(
            f"{k:>4} | {r['n']:>4} | {r['error_rate'] * 100:4.1f} | {lat['p50']:7.2f} | "
            f"{lat['p95']:7.2f} | {lat['p99']:8.2f} | {r['rps']:7.1f} | {r['isolation_leaks']:>5} |"
            f" {_mb(r['peak_working_set_mb_so_far'])}"
        )
    print("* p99 on n<1000 is descriptive only")
    print(f"wrote {out}")
    bad = any(
        r["error_rate"] > 0 or r["isolation_leaks"] or r["requests_without_ledger_rows"]
        for r in result["levels"].values()
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
