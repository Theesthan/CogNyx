"""Ledger-derived summary and the per-request inspector view.

Works from the attempt ledger alone, so it needs no wiring into the request path. Every
rate carries numerator and denominator; with no samples there are no numbers, only an
explicit empty state. Execution modes are never pooled: with several present the caller
must pick one.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict

from app.analytics.reports import CACHE_ROLES, build_cost_report
from app.analytics.stats import quantile_summary, rate
from app.schemas import AttemptRecord

LIVE_LATENCY_NOTE = (
    "Live attempt latency is dominated by roughly 21 s of Claude CLI process boot (ADR 0001): "
    "it is harness-dominated and is not gateway latency."
)
REPLAY_NOTE = "Replay rows exercise plumbing only: they are not model quality, latency or savings."


def _group(rows: Iterable[AttemptRecord]) -> dict[str, list[AttemptRecord]]:
    out: dict[str, list[AttemptRecord]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.started):
        out[r.request_id].append(r)
    return out


def served_by(attempts: Sequence[AttemptRecord]) -> str:
    """One request's served-by label from its attempts: the one derivation every view uses."""
    ok = [a for a in attempts if a.status == "ok"]
    for a in ok:
        if a.role in CACHE_ROLES:
            return a.role
    roles = {a.role for a in ok}
    for role, label in (
        ("small_draft", "small_accepted"),
        ("strong_escalated", "strong_escalated"),
        ("strong_direct", "strong_direct"),
    ):
        if role in roles:
            return label
    return "unserved"


def _quality(
    groups: Mapping[str, Sequence[AttemptRecord]], labels: Mapping[str, float]
) -> dict[str, object]:
    labeled = failed = unlabeled = 0
    total = 0.0
    for rid, attempts in groups.items():
        if served_by(attempts) == "unserved":
            failed += 1
        elif rid in labels:
            labeled += 1
            total += labels[rid]
        else:
            unlabeled += 1
    scored = labeled + failed
    return {
        "labeled": labeled,
        "failed": failed,
        "unlabeled": unlabeled,
        "denominator": len(groups),
        "coverage": asdict(rate(scored, len(groups))),
        "q": total / scored if scored else None,
        "note": "Failed and timed-out requests count as failures; unlabeled ones are excluded.",
    }


def summarize_ledger(
    rows: Sequence[AttemptRecord],
    *,
    mode: str | None,
    now: float,
    window_s: float | None = None,
    quality_labels: Mapping[str, float] | None = None,
) -> dict[str, object]:
    windowed = [r for r in rows if window_s is None or r.finished >= now - window_s]
    present = Counter(r.mode for r in windowed)
    if mode is None:
        if len(present) > 1:
            msg = f"several execution modes present {sorted(present)}: choose a mode"
            raise ValueError(msg)
        mode = next(iter(present), None)
    chosen = [r for r in windowed if r.mode == mode]
    groups = _group(chosen)
    served = {rid: served_by(a) for rid, a in groups.items()}
    with_draft = [rid for rid, a in groups.items() if any(x.role == "small_draft" for x in a)]
    escalated = [
        rid for rid in with_draft if any(x.role == "strong_escalated" for x in groups[rid])
    ]
    latency: dict[str, list[float]] = defaultdict(list)
    for r in chosen:
        latency[r.role].append((r.finished - r.started) * 1000.0)

    report = build_cost_report(chosen) if chosen else None
    coverage: dict[str, object] = {}
    if report is not None:
        for col in (report.as_metered, report.modeled):
            coverage[col.name] = {
                "known": col.rows_known + col.rows_no_provider_spend,
                "denominator": col.rows_total,
                "usage_source": col.usage_source,
            }
    unserved = [a[-1].status for rid, a in groups.items() if served[rid] == "unserved"]
    notes = [LIVE_LATENCY_NOTE] if mode == "live" else [REPLAY_NOTE] if mode == "replay" else []
    return {
        "execution_mode": mode,
        "modes_present": dict(present),
        "time_range": {
            "from": min((r.started for r in chosen), default=None),
            "to": max((r.finished for r in chosen), default=None),
            "window_s": window_s,
            "now": now,
        },
        "sample_count": len(chosen),
        "n_requests": len(groups),
        "usage_sources": dict(Counter(r.usage_source for r in chosen)),
        "route_distribution": {
            "counts": dict(Counter(v for v in served.values())),
            "denominator": len(groups),
        },
        "accepted_rate": asdict(
            rate(sum(served[rid] == "small_accepted" for rid in with_draft), len(with_draft))
        ),
        "escalated_rate": asdict(rate(len(escalated), len(with_draft))),
        "attempt_latency_ms": {k: asdict(quantile_summary(v)) for k, v in latency.items()},
        "cost_coverage": coverage,
        "quality": _quality(groups, quality_labels or {}),
        "failures": {
            "unserved_requests": len(unserved),
            "by_last_status": dict(Counter(unserved)),
            "denominator": len(groups),
        },
        "notes": notes,
    }


def inspect_request(attempts: Sequence[AttemptRecord]) -> dict[str, object]:
    """The cascade inspector view: measured ledger durations, with the mode watermark."""
    ordered = sorted(attempts, key=lambda a: a.started)
    if not ordered:
        return {
            "execution_mode": None,
            "watermark": None,
            "timeline": [],
            "end_to_end_ms": None,
        }
    t0 = ordered[0].started
    modes = {a.mode for a in ordered}
    mode = next(iter(modes)) if len(modes) == 1 else "mixed"
    return {
        "execution_mode": mode,
        "watermark": mode.upper(),
        "timeline": [
            {
                "attempt_id": a.attempt_id,
                "role": a.role,
                "model_id": a.model_id,
                "status": a.status,
                "mode": a.mode,
                "usage_source": a.usage_source,
                "offset_ms": (a.started - t0) * 1000.0,
                "duration_ms": (a.finished - a.started) * 1000.0,
                "input_tokens": a.input_tokens,
                "output_tokens": a.output_tokens,
                "harness_overhead_tokens": a.harness_overhead_tokens,
                "cost_usd": a.cost_usd,
            }
            for a in ordered
        ],
        "end_to_end_ms": (max(a.finished for a in ordered) - t0) * 1000.0,
        "note": "Durations are the ledger's recorded attempt start and finish times.",
    }
