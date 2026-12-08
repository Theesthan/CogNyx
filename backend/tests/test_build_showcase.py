"""scripts/build_showcase.py: the public Results view's data, derived, never retyped.

Every number must come from a ledger, a labels file or reports/self_evaluation.json through
the same functions the gates use. A missing input is a `missing` sentence and nulls, never a
crash and never an imputed number. Synthetic ledgers in a tmp dir; no model, no network.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from app.analytics.ledger import Ledger
from app.analytics.reports import DEFAULT_PRICE_TABLE
from app.schemas import AttemptRecord

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_showcase.py"
HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"


@pytest.fixture(scope="module")
def bs() -> Any:
    spec = importlib.util.spec_from_file_location("build_showcase", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_showcase"] = mod
    spec.loader.exec_module(mod)
    return mod


def att(rid: str, role: str, model: str, status: str = "ok", n: int = 0) -> AttemptRecord:
    return AttemptRecord(
        attempt_id=f"{rid}-{role}-{n}",
        request_id=rid,
        tenant_scope="t",
        mode="live",
        role=role,  # type: ignore[arg-type]
        model_id=model,
        provider="claude_cli",
        input_tokens=1000,
        output_tokens=200,
        harness_overhead_tokens=0,
        usage_source="provider",
        price_table_version=DEFAULT_PRICE_TABLE.version,
        actual_or_estimated="actual",
        cost_usd=None,
        started=10.0 + n,
        finished=10.5 + n,
        status=status,  # type: ignore[arg-type]
    )


def write_arm(
    reports: Path, stem: str, rows: list[AttemptRecord], labels: dict[str, float]
) -> None:
    ledger = Ledger(str(reports / f"{stem}.sqlite"))
    for r in rows:
        ledger.write_attempt(r)
    (reports / f"{stem}.labels.json").write_text(json.dumps(labels), encoding="utf-8")


RIDS = ("acc", "esc", "dir", "bad", "hit")


def tool_caps(reports: Path, *, with_small: bool = True) -> None:
    """One request per route: accepted, escalated after a rejected draft, direct, unserved,
    cache hit. The strong-only and small-only arms serve all five."""
    cascade = [
        att("acc", "small_draft", HAIKU),
        att("esc", "small_draft", HAIKU, status="rejected"),
        att("esc", "strong_escalated", SONNET, n=1),
        att("dir", "strong_direct", SONNET),
        att("bad", "strong_direct", SONNET, status="error"),
        att("hit", "cache_exact", SONNET),
    ]
    write_arm(reports, "tool_cascade", cascade, {"acc": 1.0, "esc": 1.0, "dir": 1.0, "hit": 1.0})
    strong = [att(rid, "strong_direct", SONNET) for rid in RIDS]
    write_arm(reports, "tool_strong", strong, dict.fromkeys(RIDS, 1.0))
    if with_small:
        small = [att(rid, "strong_direct", HAIKU) for rid in RIDS]
        write_arm(reports, "tool_small", small, {**dict.fromkeys(RIDS, 1.0), "dir": 0.0})


def by_id(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {w["id"]: w for w in doc["workloads"]}


def test_routes_count_an_escalation_once_and_failures_score_zero(bs: Any, tmp_path: Path) -> None:
    tool_caps(tmp_path)
    w = by_id(bs.build_showcase(tmp_path))["tool-caps"]
    assert w["routes"] == {"cache": 1, "accepted": 1, "escalated": 1, "direct": 1, "unserved": 1}
    assert w["n_requests"] == 5 and w["mode"] == "live"
    assert w["quality"]["cascade"] == pytest.approx(0.8)  # the unserved request scores 0
    assert w["quality"]["strong_only"] == pytest.approx(1.0)
    assert w["quality"]["small_only"] == pytest.approx(0.8)
    assert w["g4"]["retention"] == pytest.approx(0.8) and w["g4"]["verdict"] == "FAIL"
    assert w["g4"]["loss_pp"] == pytest.approx(20.0)
    assert w["g5"]["n"] == 5 and w["g5"]["reduction"] is not None
    assert w["g5"]["verdict"] in {"PASS", "FAIL"} and w["g5"]["measured"].startswith("modeled")
    assert w["missing"] == []


def test_evidence_names_the_files_and_carries_their_sha256(bs: Any, tmp_path: Path) -> None:
    tool_caps(tmp_path)
    ev = by_id(bs.build_showcase(tmp_path))["tool-caps"]["evidence"]
    assert ev["cascade"] == "tool_cascade.sqlite" and ev["small"] == "tool_small.sqlite"
    assert ev["strong"] == "tool_strong.sqlite"
    assert set(ev["sha256"]) == {
        f"tool_{arm}.{ext}"
        for arm in ("cascade", "strong", "small")
        for ext in ("sqlite", "labels.json")
    }
    assert all(len(h) == 64 for h in ev["sha256"].values())


def test_a_missing_small_ledger_is_null_and_a_sentence(bs: Any, tmp_path: Path) -> None:
    tool_caps(tmp_path, with_small=False)
    w = by_id(bs.build_showcase(tmp_path))["tool-caps"]
    assert w["quality"]["small_only"] is None
    assert w["evidence"]["small"] is None
    assert any("tool_small.sqlite" in m for m in w["missing"])
    assert w["routes"]["escalated"] == 1  # the rest of the row is still derived


def test_chat_caps_has_no_small_ledger_by_design(bs: Any, tmp_path: Path) -> None:
    w = by_id(bs.build_showcase(tmp_path))["chat-caps"]
    assert w["quality"]["small_only"] is None and w["evidence"]["small"] is None
    assert any("small-only" in m for m in w["missing"])


def test_nothing_present_is_nulls_and_sentences_never_a_crash(bs: Any, tmp_path: Path) -> None:
    doc = bs.build_showcase(tmp_path)
    assert [w["id"] for w in doc["workloads"]] == [
        "chat-caps",
        "chat-t2048",
        "tool-caps",
        "tool-t2048",
        "adv-caps",
        "adv-t2048",
        "arith-caps",
        "arith-t2048",
    ]
    for w in doc["workloads"]:
        assert w["n_requests"] == 0 and set(w["quality"].values()) == {None}
        assert w["g4"]["retention"] is None and w["g4"]["verdict"] == "NO DATA"
        assert w["g5"]["reduction"] is None and w["g5"]["verdict"] == "NO DATA"
        assert w["missing"]
    assert list(tmp_path.iterdir()) == []  # reading never creates an empty ledger
    assert doc["self_evaluation"] is None and doc["gates"] == []


def test_the_eight_rows_read_the_documented_files(bs: Any) -> None:
    stems = [(w.id, w.condition, w.cascade, w.strong, w.small) for w in bs.WORKLOADS]
    assert stems == [
        ("chat-caps", "caps binding", "arm_cascade", "arm_strong-only", None),
        (
            "chat-t2048",
            "+2048 thinking",
            "arm_cascade_t2048",
            "arm_strong_t2048",
            "arm_small_t2048",
        ),
        ("tool-caps", "caps binding", "tool_cascade", "tool_strong", "tool_small"),
        (
            "tool-t2048",
            "+2048 thinking",
            "tool_cascade_t2048",
            "tool_strong_t2048",
            "tool_small_t2048",
        ),
        ("adv-caps", "caps binding", "adv_cascade", "adv_strong", "adv_small"),
        ("adv-t2048", "+2048 thinking", "adv_cascade_t2048", "adv_strong_t2048", "adv_small_t2048"),
        ("arith-caps", "caps binding", "arith_cascade", "arith_strong", "arith_small"),
        (
            "arith-t2048",
            "+2048 thinking",
            "arith_cascade_t2048",
            "arith_strong_t2048",
            "arith_small_t2048",
        ),
    ]


def test_gates_are_copied_verbatim_without_detail(bs: Any, tmp_path: Path) -> None:
    gate = {
        "gate": "G5",
        "measured": "modeled 0.112 [0.049,0.209]",
        "numerator": None,
        "denominator": "40 identical requests",
        "n": 40,
        "ci_low": 0.049,
        "ci_high": 0.209,
        "mode": "live",
        "target": "modeled cost reduction >= 60%",
        "verdict": "FAIL",
        "note": "n",
        "detail": {"modeled": {"reduction": 0.112}},
    }
    doc = {
        "generated_at": "2026-12-07T17:03:53Z",
        "git_commit": "abc",
        "manifest_sha256": "f00",
        "python": "3.13",
        "price_table_version": "2026-12-04",
        "gates": [gate],
        "suites": [],
    }
    (tmp_path / "self_evaluation.json").write_text(json.dumps(doc), encoding="utf-8")
    out = bs.build_showcase(tmp_path)
    assert out["gates"] == [{k: v for k, v in gate.items() if k != "detail"}]
    assert out["self_evaluation"] == {
        "generated_at": "2026-12-07T17:03:53Z",
        "git_commit": "abc",
        "manifest_sha256": "f00",
        "price_table_version": "2026-12-04",
    }


def test_the_cli_writes_the_json_where_asked(bs: Any, tmp_path: Path) -> None:
    tool_caps(tmp_path)
    out = tmp_path / "out" / "showcase.json"
    assert bs.main(["--reports-dir", str(tmp_path), "--out", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["generated_at"].endswith("Z") and len(doc["workloads"]) == 8
