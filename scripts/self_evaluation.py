"""Measure the build against gates G1 to G9 (PRD section 6) and print the gate table.

Honest-metrics rules, enforced in code:

- A gate with no data prints NO DATA. It is never PASS.
- A replay or fixture-only result cannot satisfy G4 or G5.
- Targets are constants in GATE_TARGETS. There is no flag to move one.
- Exit status is non-zero ONLY for a hard contract, security or fault regression, that is,
  a test suite that exists and fails. An empirical gate miss prints FAIL and exits zero: it
  is a published result, not a broken build.

Run from backend/:  uv run python ../scripts/self_evaluation.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.analytics.reports import (  # noqa: E402
    DEFAULT_PRICE_TABLE,
    cost_reduction,
    quality_comparison,
)
from app.analytics.stats import rate, wilson_interval  # noqa: E402
from app.schemas import AttemptRecord  # noqa: E402

# The targets, verbatim from PRD section 6. Changing one is a PRD change, not a code change.
GATE_TARGETS: dict[str, float] = {
    "G3_min_negatives": 100,
    "G3_min_recall": 0.70,
    "G4_min_retention": 0.98,
    "G4_max_loss_pp": 2.0,
    "G5_min_reduction": 0.60,
    "G6": 15.0,
    "G7_min_valid_rate": 0.95,
    "G8_min_samples": 200,
}
G8_LEVELS = ("1", "10", "25", "50")
SEED = 20261204


@dataclass(frozen=True)
class SuiteResult:
    name: str
    passed: int
    failed: int
    total: int

    @property
    def green(self) -> bool:
        return self.total > 0 and self.failed == 0 and self.passed == self.total


@dataclass(frozen=True)
class GateRow:
    gate: str
    measured: str
    denominator: str
    n: int
    mode: str
    target: str
    verdict: str  # PASS | FAIL | NO DATA
    note: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    numerator: int | None = None
    ci_low: float | None = None
    ci_high: float | None = None


@dataclass
class Inputs:
    cognyx: list[AttemptRecord] = field(default_factory=list)
    baseline: list[AttemptRecord] = field(default_factory=list)
    labels_cognyx: dict[str, float] = field(default_factory=dict)
    labels_baseline: dict[str, float] = field(default_factory=dict)
    cache_eval: dict[str, Any] | None = None
    router_latency: dict[str, Any] | None = None
    structured_eval: dict[str, Any] | None = None
    load_report: dict[str, Any] | None = None
    sdk_suite: SuiteResult | None = None
    isolation_suite: SuiteResult | None = None
    cascade_suite: SuiteResult | None = None
    fault_suite: SuiteResult | None = None


def _no_data(gate: str, target: str, why: str, *, mode: str = "-") -> GateRow:
    return GateRow(gate, "NO DATA", "-", 0, mode, target, "NO DATA", note=why)


def _fmt(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


# --- gates -------------------------------------------------------------------


def gate_g1(i: Inputs) -> GateRow:
    target = "all contract fixtures pass"
    s = i.sdk_suite
    if s is None:
        return _no_data("G1", target, "tests/test_sdk.py not present or not run (Track A)")
    verdict = "PASS" if s.green else "FAIL"
    note = "replay fixtures only; live mode was not exercised"
    return GateRow(
        "G1", f"{s.passed}/{s.total} tests", "tests", s.total, "replay", target, verdict, note
    )


def gate_g2(i: Inputs) -> GateRow:
    target = "0 cross-tenant hits; all fault/scope/limit tests pass"
    if i.isolation_suite is None:
        return _no_data("G2", target, "tests/test_cache_isolation.py absent (Track A): no data")
    suites = [i.isolation_suite] + ([i.fault_suite] if i.fault_suite else [])
    passed = sum(s.passed for s in suites)
    total = sum(s.total for s in suites)
    verdict = "PASS" if all(s.green for s in suites) else "FAIL"
    return GateRow("G2", f"{passed}/{total} tests", "tests", total, "replay", target, verdict)


def gate_g3(i: Inputs) -> GateRow:
    t = f">=100 negatives, 0 false hits, recall >= {GATE_TARGETS['G3_min_recall']:.0%}"
    d = i.cache_eval
    if not d:
        return _no_data("G3", t, "reports/cache_eval.json absent (Track A)")
    neg, fh = int(d["negatives"]), int(d["false_hits"])
    para, hits = int(d.get("paraphrases", 0)), int(d.get("paraphrase_hits", 0))
    mode = str(d.get("mode", "replay"))
    if neg < GATE_TARGETS["G3_min_negatives"] or para <= 0:
        return _no_data("G3", t, f"only {neg} negatives and {para} paraphrases", mode=mode)
    if not d.get("models_present", False):
        # An exact-only run says nothing about semantic reuse: its recall is meaningless and
        # its zero false hits are trivially zero. Refuse to grade it rather than pass it.
        return _no_data(
            "G3", t, "the pinned semantic models were absent: exact-only run", mode=mode
        )
    ci = wilson_interval(fh, neg)
    recall = rate(hits, para)
    ok = fh == 0 and recall.value is not None and recall.value >= GATE_TARGETS["G3_min_recall"]
    return GateRow(
        "G3",
        f"{fh} false hits; recall {_fmt(recall.value, 2)}",
        f"{neg} negatives; {para} paraphrases",
        neg,
        mode,
        t,
        "PASS" if ok else "FAIL",
        note="Zero observed false hits is not proof of zero risk.",
        detail={"false_hit_ci": list(ci), "recall": asdict(recall)},
        numerator=fh,
        ci_low=ci[0],
        ci_high=ci[1],
    )


def _arm_mode(i: Inputs) -> str | None:
    modes = {r.mode for r in i.cognyx} | {r.mode for r in i.baseline}
    return next(iter(modes)) if len(modes) == 1 else None


def gate_g4(i: Inputs) -> GateRow:
    t = (
        f"retention >= {GATE_TARGETS['G4_min_retention']:.0%} and loss <= "
        f"{GATE_TARGETS['G4_max_loss_pp']:g} pp"
    )
    if not i.cognyx or not i.baseline:
        return _no_data("G4", t, "no paired cognyx and strong-only ledgers supplied")
    mode = _arm_mode(i)
    if mode is None:
        return _no_data("G4", t, "the two arms are in different or mixed execution modes")
    q = quality_comparison(i.cognyx, i.baseline, i.labels_cognyx, i.labels_baseline, seed=SEED)
    if q.n_paired == 0:
        return _no_data("G4", t, "no paired labeled outcomes", mode=mode)
    detail = asdict(q)
    measured = f"retention {_fmt(q.retention)}; loss {_fmt(q.absolute_loss_pp, 2)} pp"
    if mode == "replay":
        return GateRow(
            "G4",
            measured,
            f"{q.n_paired} paired",
            q.n_paired,
            mode,
            t,
            "NO DATA",
            note="replay or fixture-only results cannot satisfy G4",
            detail=detail,
        )
    ok = (
        q.retention is not None
        and q.retention >= GATE_TARGETS["G4_min_retention"]
        and q.absolute_loss_pp is not None
        and q.absolute_loss_pp <= GATE_TARGETS["G4_max_loss_pp"]
    )
    note = (
        f"{q.n_failed_cognyx} cognyx failures counted as quality failures; "
        f"{q.n_unlabeled} unlabeled excluded"
    )
    return GateRow(
        "G4",
        measured,
        f"{q.n_paired} paired requests",
        q.n_paired,
        mode,
        t,
        "PASS" if ok else "FAIL",
        note=note,
        detail=detail,
    )


def gate_g5(i: Inputs) -> GateRow:
    t = f"modeled cost reduction >= {GATE_TARGETS['G5_min_reduction']:.0%}"
    if not i.cognyx or not i.baseline:
        return _no_data("G5", t, "no cognyx and strong-only ledgers supplied")
    mode = _arm_mode(i)
    if mode is None:
        return _no_data("G5", t, "the two arms are in different or mixed execution modes")
    cols = {
        c: cost_reduction(i.cognyx, i.baseline, c, seed=SEED)  # type: ignore[arg-type]
        for c in ("as_metered", "modeled")
    }
    m = cols["modeled"]
    detail = {c: asdict(r) for c, r in cols.items()}
    if m.n_eligible == 0:
        return _no_data("G5", t, "no identical requests with a known modeled cost", mode=mode)
    measured = (
        f"modeled {_fmt(m.reduction)} [{_fmt(m.ci_low)},{_fmt(m.ci_high)}]; "
        f"as metered {_fmt(cols['as_metered'].reduction)}"
    )
    denominator = f"{m.n_eligible} identical requests"
    if mode == "replay":
        return GateRow(
            "G5",
            measured,
            denominator,
            m.n_eligible,
            mode,
            t,
            "NO DATA",
            note="replay or fixture-only results cannot satisfy G5",
            detail=detail,
        )
    ok = m.reduction is not None and m.reduction >= GATE_TARGETS["G5_min_reduction"]
    note = (
        f"{m.n_missing_counterfactual} missing counterfactuals, {m.n_unknown_cost} unknown-cost "
        "requests excluded. The columns are never blended. Cold/unique-only results need a "
        "prompt identity the ledger does not carry: not computed."
    )
    return GateRow(
        "G5",
        measured,
        denominator,
        m.n_eligible,
        mode,
        t,
        "PASS" if ok else "FAIL",
        note=note,
        detail=detail,
        ci_low=m.ci_low,
        ci_high=m.ci_high,
    )


def gate_g6(i: Inputs) -> GateRow:
    t = f"p95 <= {GATE_TARGETS['G6']:g} ms (features + predict)"
    d = i.router_latency
    if not d:
        return _no_data("G6", t, "reports/router_latency.json absent (Track B)")
    p95 = float(d["p95_ms"])
    ok = p95 <= GATE_TARGETS["G6"]
    # The latency is real; the model behind it may not be. A production-sized benchmark run
    # on SYNTHETIC weights measures the shape of the model, never the shipped router, and a
    # row that printed only the milliseconds would read as the latter.
    model = str(d.get("model", "")) or "unnamed model"
    note = f"measured on: {model}."
    if str(d.get("weights", "")).lower() == "synthetic" or "synthetic" in model.lower():
        note += " SYNTHETIC weights: a latency measurement only, not the trained router."
    return GateRow(
        "G6",
        f"p95 {p95:.2f} ms",
        f"{int(d['n'])} predictions",
        int(d["n"]),
        str(d.get("mode", "replay")),
        t,
        "PASS" if ok else "FAIL",
        note=note,
    )


def gate_g7(i: Inputs) -> GateRow:
    t = "100% of successful structured responses schema-compliant; valid rate >= 95%"
    d = i.structured_eval
    if not d:
        return _no_data("G7", t, "reports/structured_eval.json absent (Track B)")
    total, ok_n, compliant = int(d["total"]), int(d["successful"]), int(d["schema_compliant"])
    if total <= 0:
        return _no_data("G7", t, "no structured tasks evaluated", mode=str(d.get("mode", "-")))
    valid = rate(compliant, total)
    passed = (
        compliant == ok_n
        and valid.value is not None
        and (valid.value >= GATE_TARGETS["G7_min_valid_rate"])
    )
    return GateRow(
        "G7",
        f"valid {_fmt(valid.value, 3)}; {compliant}/{ok_n} compliant",
        f"{total} structured tasks",
        total,
        str(d.get("mode", "replay")),
        t,
        "PASS" if passed else "FAIL",
        detail={"valid_rate": asdict(valid)},
        numerator=compliant,
        ci_low=valid.ci_low,
        ci_high=valid.ci_high,
    )


def gate_g8(i: Inputs) -> GateRow:
    t = f"load 1/10/25/50 clean (n>={GATE_TARGETS['G8_min_samples']:g} each), faults green"
    lr = i.load_report
    if not lr or i.fault_suite is None:
        return _no_data("G8", t, "reports/load_test.json or the fault suite result is missing")
    levels = lr.get("levels", {})
    mode = str(lr.get("mode", "replay"))
    missing = [c for c in G8_LEVELS if c not in levels]
    thin = [c for c in G8_LEVELS if c in levels and levels[c]["n"] < GATE_TARGETS["G8_min_samples"]]
    if missing or thin:
        return _no_data("G8", t, f"missing levels {missing}, under-sampled {thin}", mode=mode)
    clean = all(
        levels[c]["error_rate"] == 0
        and levels[c]["queue_bounded"]
        and levels[c]["isolation_leaks"] == 0
        and levels[c]["requests_without_ledger_rows"] == 0
        for c in G8_LEVELS
    )
    ok = clean and i.fault_suite.green
    total = sum(int(levels[c]["n"]) for c in G8_LEVELS)
    leaks = sum(int(levels[c]["isolation_leaks"]) for c in G8_LEVELS)
    measured = "; ".join(f"c{c} err {levels[c]['error_rate']:.3f}" for c in G8_LEVELS)
    return GateRow(
        "G8",
        f"{measured}; isolation leaks {leaks}; faults {i.fault_suite.passed}/{i.fault_suite.total}",
        f"{total} requests",
        total,
        mode,
        t,
        "PASS" if ok else "FAIL",
        note="replay load measures gateway overhead only; live latency is CLI-bound (ADR 0001)",
        detail={"levels": levels},
    )


def gate_g9(_: Inputs) -> GateRow:
    return _no_data("G9", "P1 judge, drift, Pareto, ONNX", "P1 is out of scope for this build")


def evaluate_gates(i: Inputs) -> list[GateRow]:
    return [
        g(i)
        for g in (gate_g1, gate_g2, gate_g3, gate_g4, gate_g5, gate_g6, gate_g7, gate_g8, gate_g9)
    ]


def exit_code(suites: list[SuiteResult], *, gates: list[GateRow]) -> int:
    """Non-zero only for a suite that exists and fails. `gates` is accepted so the contract
    is explicit: no gate verdict, FAIL included, can change the exit status."""
    _ = gates
    return 1 if any(not s.green for s in suites) else 0


# --- output ------------------------------------------------------------------

_COLUMNS = ("gate", "measured", "denominator", "n", "mode", "target", "PASS/FAIL")


def format_table(rows: list[GateRow]) -> str:
    cells = [_COLUMNS] + [
        (r.gate, r.measured, r.denominator, str(r.n), r.mode, r.target, r.verdict) for r in rows
    ]
    widths = [max(len(c[k]) for c in cells) for k in range(len(_COLUMNS))]
    lines = [" | ".join(c[k].ljust(widths[k]) for k in range(len(_COLUMNS))) for c in cells]
    lines.insert(1, "-+-".join("-" * w for w in widths))
    return "\n".join(lines)


def to_csv(rows: list[GateRow]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        [
            "gate",
            "measured",
            "numerator",
            "denominator",
            "n",
            "ci_low",
            "ci_high",
            "mode",
            "target",
            "verdict",
            "note",
        ]
    )
    for r in rows:
        w.writerow(
            [
                r.gate,
                r.measured,
                "" if r.numerator is None else r.numerator,
                r.denominator,
                r.n,
                "" if r.ci_low is None else r.ci_low,
                "" if r.ci_high is None else r.ci_high,
                r.mode,
                r.target,
                r.verdict,
                r.note,
            ]
        )
    return buf.getvalue()


# --- I/O ---------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        loaded: dict[str, Any] = json.load(fh)
        return loaded


def run_suites() -> tuple[list[SuiteResult], dict[str, SuiteResult]]:
    """One pytest run; per-file results from the junit XML. Exit-code relevant suites are
    every file that exists."""
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "junit.xml"
        subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                f"--junitxml={xml_path}",
            ],
            cwd=REPO / "backend",
            check=False,
            capture_output=True,
            text=True,
        )
        if not xml_path.exists():
            return [SuiteResult("pytest-crashed", 0, 1, 1)], {}
        tree = ET.parse(xml_path)  # noqa: S314 - our own pytest output
    per: dict[str, list[int]] = {}
    for case in tree.iter("testcase"):
        module = case.get("classname", "").split(".")[1] if "." in case.get("classname", "") else ""
        name = f"{module}.py"
        bad = any(c.tag in ("failure", "error") for c in case)
        skipped = any(c.tag == "skipped" for c in case)
        if skipped:
            continue
        acc = per.setdefault(name, [0, 0])
        acc[1 if bad else 0] += 1
    results = {n: SuiteResult(n, p, f, p + f) for n, (p, f) in per.items()}
    return list(results.values()), results


def _ledger_rows(path: Path) -> list[AttemptRecord]:
    from app.analytics.ledger import Ledger

    return Ledger(str(path)).all_attempts()


def build_inputs(args: argparse.Namespace, reports: Path) -> tuple[Inputs, list[SuiteResult]]:
    inputs = Inputs(
        cache_eval=_load_json(reports / "cache_eval.json"),
        router_latency=_load_json(reports / "router_latency.json"),
        structured_eval=_load_json(reports / "structured_eval.json"),
        load_report=_load_json(reports / "load_test.json"),
    )
    suites: list[SuiteResult] = []
    if not args.skip_tests:
        suites, by_name = run_suites()
        inputs.sdk_suite = by_name.get("test_sdk.py")
        inputs.isolation_suite = by_name.get("test_cache_isolation.py")
        inputs.cascade_suite = by_name.get("test_cascade.py")
        inputs.fault_suite = by_name.get("test_faults.py")
    if args.cognyx_ledger and args.baseline_ledger:
        inputs.cognyx = _ledger_rows(Path(args.cognyx_ledger))
        inputs.baseline = _ledger_rows(Path(args.baseline_ledger))
    for attr, path in (
        ("labels_cognyx", args.labels_cognyx),
        ("labels_baseline", args.labels_baseline),
    ):
        if path:
            setattr(inputs, attr, json.loads(Path(path).read_text(encoding="utf-8")))
    return inputs, suites


def _git_commit() -> str:
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cognyx-ledger")
    p.add_argument("--baseline-ledger")
    p.add_argument("--labels-cognyx")
    p.add_argument("--labels-baseline")
    p.add_argument("--reports-dir", default=str(REPO / "reports"))
    p.add_argument(
        "--skip-tests",
        action="store_true",
        help="do not run pytest: suite-backed gates then print NO DATA",
    )
    args = p.parse_args(argv)
    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)

    inputs, suites = build_inputs(args, reports)
    rows = evaluate_gates(inputs)
    code = exit_code(suites, gates=rows)

    manifest = REPO / "data" / "manifests" / "run.json"
    doc = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_commit(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()
        if manifest.exists()
        else None,
        "python": platform.python_version(),
        "price_table_version": DEFAULT_PRICE_TABLE.version,
        "suites": [asdict(s) for s in suites],
        "gates": [asdict(r) for r in rows],
        "exit_code": code,
        "note": "FAIL and NO DATA are published results. Only a failing test suite sets exit 1.",
    }
    (reports / "self_evaluation.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    (reports / "self_evaluation.csv").write_text(to_csv(rows), encoding="utf-8")
    print(format_table(rows))
    for s in suites:
        if not s.green:
            print(f"HARD REGRESSION: {s.name} {s.failed} failed of {s.total}")
    print(f"\nwrote {reports / 'self_evaluation.json'} and .csv; exit {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
