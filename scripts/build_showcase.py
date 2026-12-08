"""Write reports/showcase.json: the data behind the dashboard's public, no-key Results view.

Every number is DERIVED here, through the functions the gates use, from the arm ledgers and
labels in reports/ and from reports/self_evaluation.json. Nothing is retyped from the README.
A missing input is a `missing` sentence and nulls, never a crash and never an imputed number.
The sqlite ledgers are local only (git-ignored), so each row carries the sha256 of every file
it read, for provenance.

Run from backend/:  uv run python ../scripts/build_showcase.py [--reports-dir P] [--out P]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import self_evaluation as se  # noqa: E402  (it also puts backend/ on sys.path)

from app.analytics.reports import (  # noqa: E402
    CACHE_ROLES,
    QualityComparison,
    quality_comparison,
)
from app.analytics.summary import served_by  # noqa: E402
from app.schemas import AttemptRecord  # noqa: E402

CAPS, T2048 = "caps binding", "+2048 thinking"
ROUTE_BUCKETS = {
    "small_accepted": "accepted",
    "strong_escalated": "escalated",
    "strong_direct": "direct",
    "unserved": "unserved",
}
ROUTE_KEYS = ("cache", "accepted", "escalated", "direct", "unserved")
SELF_EVAL_KEYS = ("generated_at", "git_commit", "manifest_sha256", "price_table_version")


@dataclass(frozen=True)
class Workload:
    id: str
    workload: str
    condition: str
    cascade: str
    strong: str
    small: str | None  # None: no small-only arm was run for this condition


def _pair(prefix: str, name: str) -> tuple[Workload, Workload]:
    """The caps-binding and +2048 rows of one tool workload: `<prefix>_{arm}[_t2048]`."""
    arms = (f"{prefix}_cascade", f"{prefix}_strong", f"{prefix}_small")
    return (
        Workload(f"{prefix}-caps", name, CAPS, *arms),
        Workload(f"{prefix}-t2048", name, T2048, *(f"{a}_t2048" for a in arms)),
    )


WORKLOADS: tuple[Workload, ...] = (
    Workload("chat-caps", "Chat mix", CAPS, "arm_cascade", "arm_strong-only", None),
    Workload(
        "chat-t2048", "Chat mix", T2048, "arm_cascade_t2048", "arm_strong_t2048", "arm_small_t2048"
    ),
    *_pair("tool", "Tool calls"),
    *_pair("adv", "Adversarial tool calls"),
    *_pair("arith", "Arithmetic tool calls"),
)


@dataclass(frozen=True)
class Arm:
    rows: list[AttemptRecord]
    labels: dict[str, float]
    ledger: str | None  # the ledger's file name, only when it exists
    sha256: dict[str, str]
    missing: list[str]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_arm(reports: Path, stem: str | None, arm: str) -> Arm:
    """One arm's rows and labels. Never opens a Ledger on an absent path: that would create
    an empty sqlite file and read it as zero requests."""
    if stem is None:
        why = f"No {arm} ledger exists for this condition, so {arm} quality is not reported."
        return Arm([], {}, None, {}, [why])
    ledger, labels = reports / f"{stem}.sqlite", reports / f"{stem}.labels.json"
    hashes = {p.name: _sha256(p) for p in (ledger, labels) if p.is_file()}
    missing = [
        f"{p.name} (the {arm} {kind}) is absent, so every number that needs it is null."
        for p, kind in ((ledger, "ledger"), (labels, "labels"))
        if not p.is_file()
    ]
    rows = se._ledger_rows(ledger) if ledger.is_file() else []
    scores = json.loads(labels.read_text(encoding="utf-8")) if labels.is_file() else {}
    name = ledger.name if ledger.is_file() else None
    return Arm(rows, {str(k): float(v) for k, v in scores.items()}, name, hashes, missing)


def count_routes(rows: list[AttemptRecord]) -> dict[str, int]:
    """Per request served-by over the cascade ledger, via the one shared derivation."""
    groups: dict[str, list[AttemptRecord]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r.started):
        groups[r.request_id].append(r)
    labels = (served_by(attempts) for attempts in groups.values())
    counts = Counter("cache" if s in CACHE_ROLES else ROUTE_BUCKETS[s] for s in labels)
    return {k: counts.get(k, 0) for k in ROUTE_KEYS}


def _compare(arm: Arm, strong: Arm) -> QualityComparison | None:
    if not arm.rows or not strong.rows:
        return None
    return quality_comparison(arm.rows, strong.rows, arm.labels, strong.labels, seed=se.SEED)


def quality(cascade: Arm, strong: Arm, small: Arm) -> dict[str, float | None]:
    """Paired q values; an unserved request scores 0 (quality_comparison's own rule)."""
    qc, qs = _compare(cascade, strong), _compare(small, strong)
    strong_q = next((c.q_strong for c in (qc, qs) if c and c.q_strong is not None), None)
    return {
        "small_only": qs.q_cognyx if qs else None,
        "strong_only": strong_q,
        "cascade": qc.q_cognyx if qc else None,
    }


def gate_rows(cascade: Arm, strong: Arm) -> tuple[dict[str, Any], dict[str, Any]]:
    """This workload's G4 and G5, computed by self_evaluation's own gate functions."""
    inputs = se.Inputs(
        cognyx=cascade.rows,
        baseline=strong.rows,
        labels_cognyx=cascade.labels,
        labels_baseline=strong.labels,
    )
    g4, g5 = se.gate_g4(inputs), se.gate_g5(inputs)
    modeled = g5.detail.get("modeled", {})
    return (
        {
            "retention": g4.detail.get("retention"),
            "loss_pp": g4.detail.get("absolute_loss_pp"),
            "measured": g4.measured,
            "verdict": g4.verdict,
        },
        {
            "reduction": modeled.get("reduction"),
            "ci_low": modeled.get("ci_low"),
            "ci_high": modeled.get("ci_high"),
            "n": g5.n,
            "measured": g5.measured,
            "verdict": g5.verdict,
        },
    )


def _mode(arms: tuple[Arm, ...]) -> str | None:
    modes = {r.mode for a in arms for r in a.rows}
    if len(modes) > 1:
        return "mixed"
    return next(iter(modes), None)


def build_workload(reports: Path, w: Workload) -> dict[str, Any]:
    cascade = load_arm(reports, w.cascade, "cascade")
    strong = load_arm(reports, w.strong, "strong-only")
    small = load_arm(reports, w.small, "small-only")
    g4, g5 = gate_rows(cascade, strong)
    arms = (cascade, strong, small)
    return {
        "id": w.id,
        "workload": w.workload,
        "condition": w.condition,
        "mode": _mode(arms),
        "n_requests": len({r.request_id for r in cascade.rows}),
        "quality": quality(cascade, strong, small),
        "routes": count_routes(cascade.rows),
        "g4": g4,
        "g5": g5,
        "evidence": {
            "cascade": cascade.ledger,
            "strong": strong.ledger,
            "small": small.ledger,
            "sha256": {k: v for a in arms for k, v in a.sha256.items()},
        },
        "missing": [m for a in arms for m in a.missing],
    }


def self_evaluation_section(reports: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """The header fields and the gate rows, verbatim from self_evaluation.json minus detail."""
    doc = se._load_json(reports / "self_evaluation.json")
    if doc is None:
        return None, []
    gates = [{k: v for k, v in g.items() if k != "detail"} for g in doc.get("gates", [])]
    return {k: doc.get(k) for k in SELF_EVAL_KEYS}, gates


def build_showcase(reports: Path) -> dict[str, Any]:
    header, gates = self_evaluation_section(reports)
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "self_evaluation": header,
        "gates": gates,
        "workloads": [build_workload(reports, w) for w in WORKLOADS],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports-dir", default=str(se.REPO / "reports"))
    p.add_argument("--out", default=None, help="default: <reports-dir>/showcase.json")
    args = p.parse_args(argv)
    reports = Path(args.reports_dir)
    out = Path(args.out) if args.out else reports / "showcase.json"
    doc = build_showcase(reports)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    gaps = sum(len(w["missing"]) for w in doc["workloads"])
    print(f"wrote {out}: {len(doc['workloads'])} workloads, {gaps} missing inputs named")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
