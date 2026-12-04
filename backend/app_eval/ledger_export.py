"""Export an evaluation arm into a real ledger, plus the per-request quality labels.

G4 and G5 read `AttemptRecord` rows, not eval reports. Writing the eval through the real
`Ledger` means the gates grade the same shape of row the gateway writes, and the modeled
cost column is computed by the same pure functions production uses. It also forces the
honest thing: a rejected draft becomes a row of its own, because it was paid for.

Pairing: `request_id` is the eval item id, so the two arms pair item by item. A cascade
item's attempts are matched to their item through the provider request key, not through
list order, so a concurrent run cannot misattribute a draft to the wrong item.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from app.analytics.ledger import Ledger
from app.schemas import AttemptRecord, AttemptRole, AttemptStatus, ExecutionMode, UsageSource

PRICE_TABLE_VERSION = "2026-12-04"
_ROLES: frozenset[str] = frozenset(
    {"small_draft", "strong_direct", "strong_escalated", "cache_exact", "cache_semantic"}
)
_STATUSES: frozenset[str] = frozenset({"ok", "error", "timeout", "cancelled"})


def _status(raw: object) -> AttemptStatus:
    """`crashed` is a harness word, not a ledger word: it maps to error, never to ok."""
    value = str(raw)
    return cast("AttemptStatus", value if value in _STATUSES else "error")


def _record(
    *,
    request_id: str,
    role: str,
    model_id: str,
    input_tokens: int | None,
    output_tokens: int | None,
    harness_overhead_tokens: int,
    cost_usd: float | None,
    usage_source: str,
    execution_mode: str,
    status: AttemptStatus,
    started: float,
    finished: float,
) -> AttemptRecord:
    return AttemptRecord(
        attempt_id=f"att_{uuid.uuid4().hex[:12]}",
        request_id=request_id,
        tenant_scope="eval",
        mode=cast("ExecutionMode", execution_mode),
        role=cast("AttemptRole", role if role in _ROLES else "strong_direct"),
        model_id=model_id,
        provider="claude_cli",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        harness_overhead_tokens=harness_overhead_tokens,
        usage_source=cast("UsageSource", usage_source),
        price_table_version=PRICE_TABLE_VERSION,
        actual_or_estimated="actual" if usage_source == "provider" else "estimated",
        cost_usd=cost_usd,
        started=started,
        finished=finished,
        status=status,
    )


EVAL_TENANT = "eval"


def _assert_replaceable(ledger_path: str) -> None:
    """Refuse to delete a ledger this exporter did not write.

    `--ledger` names a file that gets REPLACED. Pointed at a real ledger it would silently
    destroy an audit trail, so an existing file is only replaceable when every row in it is
    an evaluation row. An unreadable file is left alone for the same reason.
    """
    path = Path(ledger_path)
    if not path.exists() or path.stat().st_size == 0:
        return
    probe = Ledger(path=ledger_path)
    try:
        foreign = [r for r in probe.all_attempts() if r.tenant_scope != EVAL_TENANT]
    except Exception as exc:  # noqa: BLE001 - unreadable means "not ours", so do not delete
        msg = f"{ledger_path} exists and could not be read as an evaluation ledger: {exc}"
        raise ValueError(msg) from exc
    finally:
        probe.close()
    if foreign:
        msg = (
            f"{ledger_path} is not an evaluation ledger: {len(foreign)} of its rows belong "
            f"to another tenant scope. Refusing to replace it; choose another --ledger path."
        )
        raise ValueError(msg)


def export_arm(
    ledger_path: str,
    rows: Sequence[Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]] | None = None,
    keys: Mapping[str, str] | None = None,
    fresh: bool = True,
) -> dict[str, float]:
    """Write one arm's attempts to `ledger_path`; return {request_id: score}.

    `fresh` replaces the file rather than appending to it, because this is a per-run
    evidence export and not the production audit ledger.

    `rows` are the eval's per-item rows. For a single-model arm each row IS the attempt.
    For the cascade arm, pass `attempts` (every attempt, with the model that made it) and
    `keys` (item id -> provider request key); each item then contributes one row per
    attempt, all under that item's request_id.

    The label is the served answer's score, one per request, including 0.0 for a failure:
    a failed request is a quality failure, never a missing sample.
    """
    # The Ledger is append-only, which is right for the production audit trail and wrong
    # for a per-run evidence export: re-running one arm into the same file doubled its rows
    # and silently inverted the G5 comparison. An evidence export replaces its own file.
    if fresh and ledger_path != ":memory:":
        _assert_replaceable(ledger_path)
        Path(ledger_path).unlink(missing_ok=True)
    ledger = Ledger(path=ledger_path)
    labels: dict[str, float] = {}
    by_key: dict[str, list[Mapping[str, Any]]] = {}
    for attempt in attempts or ():
        by_key.setdefault(str(attempt.get("request_key", "")), []).append(attempt)

    for row in rows:
        item_id = str(row["id"])
        labels[item_id] = float(row["score"])
        status = _status(row.get("status", "ok"))
        mode = str(row.get("execution_mode", "live"))
        latency_s = float(row.get("latency_ms") or 0.0) / 1000.0
        finished = time.time()
        started = finished - latency_s

        key = (keys or {}).get(item_id, "")
        item_attempts = by_key.get(key, [])
        if not item_attempts:
            ledger.write_attempt(
                _record(
                    request_id=item_id,
                    role="strong_direct",
                    model_id=str(row["model_id"]),
                    input_tokens=row.get("input_tokens"),
                    output_tokens=row.get("output_tokens"),
                    harness_overhead_tokens=int(row.get("harness_overhead_tokens") or 0),
                    cost_usd=row.get("cost_usd"),
                    usage_source=str(row.get("usage_source", "unknown")),
                    execution_mode=mode,
                    status=status,
                    started=started,
                    finished=finished,
                )
            )
            continue

        # Spread the item's measured latency over its attempts in order. The split is
        # nominal and never feeds a published latency number; the gates use cost and
        # quality. Attempt order is preserved so a draft precedes its escalation.
        span = latency_s / len(item_attempts) if item_attempts else 0.0
        for index, attempt in enumerate(item_attempts):
            a_started = started + index * span
            ledger.write_attempt(
                _record(
                    request_id=item_id,
                    role=str(attempt.get("role", "strong_direct")),
                    model_id=str(attempt["model_id"]),
                    input_tokens=attempt.get("input_tokens"),
                    output_tokens=attempt.get("output_tokens"),
                    harness_overhead_tokens=int(attempt.get("harness_overhead_tokens") or 0),
                    cost_usd=attempt.get("cost_usd_as_metered"),
                    usage_source=str(attempt.get("usage_source", "unknown")),
                    execution_mode=mode,
                    # Only the LAST attempt carries the served outcome; an earlier attempt
                    # in a multi-attempt item is a draft that was not served.
                    status=status if index == len(item_attempts) - 1 else "error",
                    started=a_started,
                    finished=a_started + span,
                )
            )
    # Release the handle: on Windows an open connection would stop the NEXT export from
    # replacing this file, which is exactly the bug `fresh` exists to prevent.
    ledger.close()
    return labels
