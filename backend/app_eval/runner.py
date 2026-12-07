"""Run the held-out evaluation set against a provider and write a provenanced report.

What this module refuses to do is as important as what it does: it never drops a failed
item, never infers a cost it was not given, and never writes a report without the
execution mode, the eval set hash and the sample count attached.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.providers.base import Deadline, ProviderAdapter, ProviderError, ProviderRequest
from app_eval.checks import run_check
from app_eval.scoring import aggregate

ROOT = Path(__file__).resolve().parents[2]
EVALSET = ROOT / "data" / "evalset" / "evalset.jsonl"
REPORTS = ROOT / "reports" / "eval_runs"

# Recorded so a number can never be read against the wrong machine (PRD section 6).
HARDWARE = {
    "cpu": "Intel Core i5-1235U, 10 cores / 12 threads",
    "ram_gb": 15.7,
    "gpu": "NVIDIA MX550 2GB, unused for inference",
    "os": platform.platform(),
    "python": platform.python_version(),
}


def load_evalset(path: Path = EVALSET) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evalset_sha256(path: Path = EVALSET) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_pilot(entries: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Pick a pilot subset that is balanced across tasks AND spread across groups.

    Taking the first N per task would hand the math slice nothing but multiplication,
    which is the easiest group, and overstate the small model. Round-robin over groups
    instead: the pilot touches every template before it takes a second item from any.
    Deterministic, because a pilot nobody can reproduce is not evidence.
    """
    if limit <= 0 or limit >= len(entries):
        return entries

    by_task: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for entry in entries:
        task = str(entry["task"])
        group = str(entry["group"])
        by_task.setdefault(task, {}).setdefault(group, []).append(entry)

    tasks = sorted(by_task)
    per_task = limit // len(tasks)
    remainder = limit - per_task * len(tasks)

    picked: list[dict[str, Any]] = []
    for index, task in enumerate(tasks):
        want = per_task + (1 if index < remainder else 0)
        groups = [list(by_task[task][g]) for g in sorted(by_task[task])]
        taken: list[dict[str, Any]] = []
        depth = 0
        while len(taken) < want and any(len(g) > depth for g in groups):
            for group_items in groups:
                if len(taken) >= want:
                    break
                if len(group_items) > depth:
                    taken.append(group_items[depth])
            depth += 1
        picked.extend(taken)
    return picked


def with_thinking_allowance(
    entries: list[dict[str, Any]], tokens: int
) -> list[dict[str, Any]]:
    """The same items, each with `tokens` more output budget.

    Item caps were written for the visible answer. The Claude CLI cannot switch thinking off
    (measured 2026-12-06 under MAX_THINKING_TOKENS=0, --effort low, no user settings, and
    alwaysThinkingEnabled=false), and thinking spends the same cap, so a binding cap measures
    the harness rather than the model. Applied to every item and both arms alike, and
    recorded in every report, so it changes the condition and never one item's difficulty.
    """
    if tokens < 0:
        msg = f"thinking allowance must be >= 0 tokens, got {tokens}"
        raise ValueError(msg)
    return [{**e, "max_output_tokens": int(e["max_output_tokens"]) + tokens} for e in entries]


def provider_request_for(
    entry: dict[str, Any], model_id: str, model_revision: str
) -> ProviderRequest:
    """The one place an eval item becomes a provider request.

    Shared so that a caller computing an item's cache key (to pair cascade attempts back to
    their item) cannot drift from what run_one actually sends.
    """
    return ProviderRequest(
        model_id=model_id,
        model_revision=model_revision,
        messages=[dict(m) for m in entry["messages"]],
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=int(entry["max_output_tokens"]),
        stop=None,
        # An item's OWN declared format wins. The hardcoded json_object only ever meant
        # "must be valid JSON", so a draft that parsed but matched nothing could be
        # accepted and G7 certified the weaker guarantee. json_object remains the default
        # for the chat set's json task, which declares no schema of its own.
        response_format=_response_format(entry),
    )


def _response_format(entry: dict[str, Any]) -> dict[str, Any] | None:
    declared = entry.get("response_format")
    if isinstance(declared, dict):
        return declared
    return {"type": "json_object"} if entry.get("task") == "json" else None


async def run_one(
    entry: dict[str, Any],
    provider: ProviderAdapter,
    model_id: str,
    model_revision: str,
    deadline_s: float,
) -> dict[str, Any]:
    request = provider_request_for(entry, model_id, model_revision)
    started = time.monotonic()
    base = {
        "id": entry["id"],
        "task": entry["task"],
        "group": entry["group"],
        "model_id": model_id,
        # On the ROW, because the row is the evidence: the G7 writer has to tell a
        # structured item from a free-text one, and the entry is not in the report.
        "response_format": request.response_format,
    }
    try:
        result = await provider.generate(request, Deadline.after(deadline_s))
    except ProviderError as exc:
        # The attempt still happened. Its cost is unknown, which is not the same as zero.
        # A deadline kill is labeled "timeout" so infrastructure slowness on a shared
        # laptop cannot be read later as the model getting the answer wrong.
        status = "timeout" if "deadline" in str(exc).lower() else "error"
        return {
            **base,
            "score": 0.0,
            "status": status,
            "detail": str(exc)[:300],
            "answer": None,
            "input_tokens": None,
            "output_tokens": None,
            "harness_overhead_tokens": 0,
            "cost_usd": None,
            "usage_source": "unknown",
            "execution_mode": "live",
            "latency_ms": (time.monotonic() - started) * 1000.0,
        }
    except Exception as exc:  # noqa: BLE001
        # One bad item costs one row, never the sweep. A PermissionError from temp
        # directory cleanup aborted a 40-item pilot after 4 items because only
        # ProviderError was caught. CancelledError is a BaseException and still
        # propagates, so a real cancellation is not swallowed here.
        return {
            **base,
            "score": 0.0,
            "status": "crashed",
            "detail": f"{type(exc).__name__}: {exc}"[:300],
            "answer": None,
            "input_tokens": None,
            "output_tokens": None,
            "harness_overhead_tokens": 0,
            "cost_usd": None,
            "usage_source": "unknown",
            "execution_mode": "live",
            "latency_ms": (time.monotonic() - started) * 1000.0,
        }
    check = run_check(result.text, dict(entry["check"]))
    # A truncated answer is scored on what it says, but labeled, so a cap overrun is never
    # read later as the model computing a wrong value.
    detail = (
        check.detail
        if result.finish_reason == "stop"
        else f"finish_reason={result.finish_reason}: {check.detail}"
    )
    return {
        **base,
        "score": check.score,
        "status": "ok",
        "detail": detail,
        "answer": result.text[:2000],
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "harness_overhead_tokens": result.harness_overhead_tokens,
        "cost_usd": result.cost_usd,
        "usage_source": result.usage_source,
        "execution_mode": result.execution_mode,
        "latency_ms": (time.monotonic() - started) * 1000.0,
    }


async def run_items(
    entries: list[dict[str, Any]],
    provider: ProviderAdapter,
    model_id: str,
    model_revision: str,
    concurrency: int = 4,
    deadline_s: float = 180.0,
    on_done: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run every item. Concurrency is bounded because the provider is a subprocess.

    `on_done` fires as each item lands, in completion order. A long sweep with no
    per-item output is indistinguishable from a hang, which is not a theoretical
    concern: it cost real debugging time on the first pilot.
    """
    semaphore = asyncio.Semaphore(max(1, concurrency))
    total = len(entries)
    done = 0
    lock = asyncio.Lock()

    async def guarded(entry: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        async with semaphore:
            row = await run_one(entry, provider, model_id, model_revision, deadline_s)
        async with lock:
            done += 1
            if on_done is not None:
                on_done(done, total, row)
        return row

    return list(await asyncio.gather(*(guarded(e) for e in entries)))


def write_report(
    rows: list[dict[str, Any]],
    target: str,
    model_id: str,
    execution_mode: str,
    evalset_sha256: str,
    out_dir: Path = REPORTS,
    extra: dict[str, Any] | None = None,
) -> Path:
    known = [r for r in rows if r.get("cost_usd") is not None]
    unknown = len(rows) - len(known)
    latencies = sorted(float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None)
    status_counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get("status", "ok"))
        status_counts[key] = status_counts.get(key, 0) + 1
    timeouts = status_counts.get("timeout", 0)

    caveats = [
        (
            f"{timeouts} of {len(rows)} items were killed by the request deadline and are "
            "counted as quality failures, per PRD section 6. A non-zero timeout count means "
            "this score is depressed by infrastructure, not only by the model."
        )
        if timeouts
        else "No items were killed by the deadline, so no timeout caveat applies.",
        (
            "Authored eval set: this measures the pair on these 24 groups and nothing wider "
            "(docs/DATA_NOTES.md)."
        ),
    ]

    doc: dict[str, Any] = {
        "target": target,
        "status_counts": status_counts,
        "caveats": caveats,
        "model_id": model_id,
        "execution_mode": execution_mode,
        "evalset_sha256": evalset_sha256,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware": HARDWARE,
        "summary": aggregate(rows),
        "cost": {
            "total_usd": round(sum(float(r["cost_usd"]) for r in known), 6),
            "rows_with_known_cost": len(known),
            "rows_with_unknown_cost": unknown,
            # A partial total is labeled partial so it cannot be quoted as the total.
            "total_is_partial": unknown > 0,
            "basis": "CLI reported total_cost_usd, costBasis=list, harness preamble included",
            "note": (
                "Harness preamble is included here. The modeled per-token column with the "
                "preamble excluded lives in the cost report, per docs/adr/0001."
            ),
        },
        "latency_ms": (
            {
                "p50": latencies[len(latencies) // 2],
                "p95": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))],
                "n": len(latencies),
                "note": (
                    "Live mode is dominated by CLI process boot and is not gateway latency "
                    "(docs/adr/0001)."
                ),
            }
            if latencies
            else None
        ),
        "rows": rows,
    }
    if extra:
        doc.update(extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{target}-{stamp}.json"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    return path
