"""Train, calibrate and honestly evaluate the router (PRD J03).

PILOT WARNING. The PRD asks for at least 500 paired training and calibration examples and 200
held-out ones. A pilot has a few dozen. Anything this script prints on pilot data is a pilot:
metrics have very wide intervals, the calibration split is a handful of rows, and nothing here
is a trained production router. The artifact is stamped status="pilot" and the routing policy
refuses to serve it unless explicitly enabled. If the labels do not support training (a
single class, or too few of one), the script says so, writes NO artifact, and the router
stays strong-only. A small honest result is the deliverable.

Method: family-grouped, task-stratified split (train / calibration / test, disjoint by
source, template and near-duplicate family). Baselines first (base rate, token-length
heuristic, logistic regression), then LightGBM with fixed, untuned hyperparameters. Platt
scaling on the calibration split. tau is fit on the CALIBRATION split only; the test split is
touched once, for reporting. Feature importance is global gain, never per-request.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402

from app.router import calibration as C  # noqa: E402
from app.router import classifier as M  # noqa: E402
from app.router import splits as S  # noqa: E402
from app.router.artifacts import save_artifact  # noqa: E402
from app.router.features import (  # noqa: E402
    FEATURE_NAMES,
    FEATURE_SCHEMA_HASH,
    extract_features,
    fit_domain_vocab,
)

PILOT_MIN_EXAMPLES = 500  # PRD: below this the result is a pilot
MIN_CLASS_IN_TRAIN = 2
BOOTSTRAP_REPS = 1000
LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "num_leaves": 4,
    "min_data_in_leaf": 2,
    "min_sum_hessian_in_leaf": 1e-3,
    "min_data_in_bin": 1,
    "feature_pre_filter": False,
    "learning_rate": 0.1,
    "verbosity": -1,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
    "bagging_fraction": 1.0,
    "feature_fraction": 1.0,
}
LGBM_ROUNDS = 30


def _sha(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _environment() -> dict[str, str]:
    pkgs = {n: md.version(n) for n in ("numpy", "scipy", "scikit-learn", "lightgbm")}
    return {"python": platform.python_version(), "platform": platform.platform(), **pkgs}


def _boot(fn: Any, p: np.ndarray, y: np.ndarray, fam: list[str], seed: int) -> dict[str, Any]:
    """Percentile bootstrap that resamples whole FAMILIES, since rows within one are not
    independent. With a pilot-sized test set the interval is wide, and that is the point."""
    rng = random.Random(seed)  # noqa: S311
    members: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(fam):
        members[f].append(i)
    keys = sorted(members)
    vals: list[float] = []
    for _ in range(BOOTSTRAP_REPS):
        idx = [i for k in (rng.choice(keys) for _ in keys) for i in members[k]]
        v = fn(p[idx], y[idx])
        if not np.isnan(v):
            vals.append(float(v))
    if len(vals) < 20:
        return {"lo": None, "hi": None, "valid_resamples": len(vals)}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi), "valid_resamples": len(vals)}


def _num(v: float) -> float | None:
    return None if np.isnan(v) else float(v)


def _metrics(p: np.ndarray, y: np.ndarray, fam: list[str], tau: float, seed: int) -> dict[str, Any]:
    finite_tau = tau if np.isfinite(tau) else 2.0
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "pr_auc": _num(C.average_precision(p, y)),
        "auroc": _num(C.auroc(p, y)),
        "brier": C.brier(p, y),
        "ece": C.ece(p, y),
        "ci95": {
            "brier": _boot(C.brier, p, y, fam, seed),
            "auroc": _boot(C.auroc, p, y, fam, seed),
        },
        "confusion_at_0.5": C.confusion(p, y, 0.5),
        "confusion_at_tau": C.confusion(p, y, finite_tau),
        "risk_coverage": [[round(c, 4), round(r, 4)] for c, r in C.risk_coverage(p, y)],
    }


def _score_all(model: M.ScoreModel, x: np.ndarray) -> np.ndarray:
    return np.array([model.score(list(r)) for r in x])


def _fit_models(xtr: np.ndarray, ytr: np.ndarray, seed: int) -> dict[str, M.ScoreModel]:
    from sklearn.linear_model import LogisticRegression

    mean, scale = xtr.mean(axis=0), xtr.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=seed).fit((xtr - mean) / scale, ytr)
    import lightgbm as lgb

    booster = lgb.train({**LGBM_PARAMS, "seed": seed}, lgb.Dataset(xtr, label=ytr), LGBM_ROUNDS)
    return {
        "constant": M.ConstantModel(p=(float(ytr.sum()) + 1) / (len(ytr) + 2)),
        "token_count": M.TokenCountModel(),
        "logistic": M.LinearModel(
            mean=mean.tolist(),
            scale=scale.tolist(),
            coef=lr.coef_[0].tolist(),
            intercept=float(lr.intercept_[0]),
        ),
        "lightgbm": M.LightGbmModel(model_str=booster.model_to_string()),
    }


def _rows_for(rows: list[dict[str, Any]], split: list[str], name: str) -> list[int]:
    return [i for i, s in enumerate(split) if s == name]


def _write(out_dir: Path, doc: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_report.json").write_text(
        json.dumps(doc, indent=1, sort_keys=True, default=str), encoding="utf-8", newline="\n"
    )


def run(
    rows: list[dict[str, Any]],
    texts: dict[str, str],
    out_dir: Path,
    *,
    seed: int,
    judge_catch_rate: float,
    quality_floor_rel: float,
    max_latency_ratio: float,
    split_out: Path | None = None,
) -> dict[str, Any]:
    usable = [r for r in rows if r["y"] is not None and not r["uncertain"]]
    excluded = [r for r in rows if r["y"] is None or r["uncertain"]]
    report: dict[str, Any] = {
        "banner": "PILOT: not a production router. Wide intervals. See the PRD J03 target.",
        "seed": seed,
        "environment": _environment(),
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "excluded_uncertain": {
            "count": len(excluded),
            "reasons": dict(Counter(r["label_reason"] for r in excluded)),
        },
        "usable_examples": len(usable),
        "pilot_min_examples": PILOT_MIN_EXAMPLES,
        "assumptions": {
            "judge_catch_rate": judge_catch_rate,
            "quality_floor_rel": quality_floor_rel,
            "max_latency_ratio": max_latency_ratio,
            "cost_column": "as metered through the CLI harness, list cost (ADR 0001)",
            "latency_note": "wall clock through the CLI, harness dominated",
        },
    }
    ptexts = [texts[r["prompt_id"]] for r in usable]
    fam = S.merge_near_duplicates(ptexts, [r["group"] for r in usable])
    split = S.grouped_split([r["task"] for r in usable], fam, seed)
    fam_by_split = {s: {f for f, sp in zip(fam, split, strict=True) if sp == s} for s in S.SPLITS}
    disjoint = all(
        not (fam_by_split[a] & fam_by_split[b]) for a in S.SPLITS for b in S.SPLITS if a < b
    )
    idx = {s: _rows_for(usable, split, s) for s in S.SPLITS}
    report["splits"] = {
        "rows": {s: len(v) for s, v in idx.items()},
        "families_disjoint": disjoint,
        "families": {s: len(fam_by_split[s]) for s in S.SPLITS},
        "by_task": {s: dict(Counter(usable[i]["task"] for i in idx[s])) for s in S.SPLITS},
    }
    if split_out is not None:
        split_out.write_text(
            json.dumps(
                {r["prompt_id"]: sp for r, sp in zip(usable, split, strict=True)},
                indent=1,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    y_all = np.array([r["y"] for r in usable], dtype=float)
    y = {s: y_all[idx[s]] for s in S.SPLITS}
    report["label_balance"] = {
        s: {"n": int(len(y[s])), "positives": int(y[s].sum())} for s in S.SPLITS
    }
    if (
        len(y["train"]) == 0
        or y["train"].sum() < MIN_CLASS_IN_TRAIN
        or len(y["train"]) - y["train"].sum() < MIN_CLASS_IN_TRAIN
    ):
        return _insufficient(report, usable, idx, fam, y, seed, out_dir)

    vocab = fit_domain_vocab([ptexts[i] for i in idx["train"]])  # TRAIN prompts only
    x_all = np.array(
        [extract_features([{"role": "user", "content": t}], vocab).values for t in ptexts]
    )
    x = {s: x_all[idx[s]] for s in S.SPLITS}
    if len(set(y["calibration"])) < 2:
        report["status"] = "calibration_unavailable"
        report["note"] = "the calibration split has one class; Platt scaling cannot be fit"
        return _finish(report, out_dir, None)
    models = _fit_models(x["train"], y["train"], seed)
    return _evaluate(
        report,
        models,
        vocab,
        usable,
        idx,
        fam,
        x,
        y,
        out_dir,
        seed,
        (judge_catch_rate, quality_floor_rel, max_latency_ratio),
    )


def _insufficient(
    report: dict[str, Any],
    usable: list[dict[str, Any]],
    idx: dict[str, list[int]],
    fam: list[str],
    y: dict[str, np.ndarray],
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    report["status"] = "insufficient_label_variance"
    report["note"] = (
        f"train has {int(y['train'].sum())} positives of {len(y['train'])}: fewer "
        f"than {MIN_CLASS_IN_TRAIN} of one class. No model was trained and NO "
        "artifact was written; the router stays strong-only."
    )
    report["models"] = {}
    if len(y["train"]) and len(y["test"]):
        base = (float(y["train"].sum()) + 1) / (len(y["train"]) + 2)
        p = np.full(len(y["test"]), base)
        tf = [fam[i] for i in idx["test"]]
        report["models"]["constant"] = _metrics(p, y["test"], tf, float("inf"), seed)
    return _finish(report, out_dir, None)


def _finish(report: dict[str, Any], out_dir: Path, artifact_sha: str | None) -> dict[str, Any]:
    report["hashes"] = {
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "artifact_sha256": artifact_sha,
        "report_content_sha256": _sha({k: v for k, v in report.items() if k != "hashes"}),
    }
    _write(out_dir, report)
    return report


def _evaluate(
    report: dict[str, Any],
    models: dict[str, M.ScoreModel],
    vocab: Any,
    usable: list[dict[str, Any]],
    idx: dict[str, list[int]],
    fam: list[str],
    x: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    out_dir: Path,
    seed: int,
    policy_args: tuple[float, float, float],
) -> dict[str, Any]:
    catch, floor, lat_cap = policy_args
    cal_rows = [usable[i] for i in idx["calibration"]]
    test_rows = [usable[i] for i in idx["test"]]
    cols = lambda rs: dict(  # noqa: E731
        cs=[r["small"]["cost_usd"] or 0.0 for r in rs],
        cx=[r["strong"]["cost_usd"] or 0.0 for r in rs],
        ls=[r["small"]["wall_ms"] for r in rs],
        lx=[r["strong"]["wall_ms"] for r in rs],
        qx=[1.0 if r["strong"]["grade"]["correct"] else 0.0 for r in rs],
    )
    cc, tc = cols(cal_rows), cols(test_rows)
    tfam = [fam[i] for i in idx["test"]]
    report["models"], taus, scalers = {}, {}, {}
    for name, model in models.items():
        z_cal, z_test = _score_all(model, x["calibration"]), _score_all(model, x["test"])
        if name == "constant":
            scaler = C.PlattScaler(1.0, 0.0)  # the base rate is already a probability
        else:
            scaler = C.fit_platt(z_cal, y["calibration"])
        scalers[name] = scaler
        p_cal = np.array([scaler.apply(v) for v in z_cal])
        p_test = np.array([scaler.apply(v) for v in z_test])
        fit = C.fit_tau(
            p_cal,
            y["calibration"],
            cc["cs"],
            cc["cx"],
            cc["ls"],
            cc["lx"],
            cc["qx"],
            judge_catch_rate=catch,
            quality_floor_rel=floor,
            max_latency_ratio=lat_cap,
        )
        taus[name] = fit
        report["models"][name] = {
            "platt": scaler.to_dict(),
            "tau": None if np.isinf(fit.tau) else fit.tau,
            "tau_fit_on": "calibration",
            "tau_feasible": fit.feasible,
            "calibration_set_cost_vs_strong": [fit.expected_cost, fit.baseline_cost],
            "test": _metrics(p_test, y["test"], tfam, fit.tau, seed),
            "calibration_brier": C.brier(p_cal, y["calibration"]),
        }
        report["models"][name]["replay_on_test"] = _replay(
            p_test, y["test"], test_rows, tc, fit.tau, catch
        )
    report["per_task_lightgbm_test"] = _per_task(
        models["lightgbm"], scalers["lightgbm"], x["test"], test_rows, taus["lightgbm"].tau
    )
    report["baselines_replay_on_test"] = _fixed_replay(y["test"], test_rows, tc)
    lgbm = models["lightgbm"]
    assert isinstance(lgbm, M.LightGbmModel)
    gains = lgbm._booster.feature_importance("gain")  # noqa: SLF001
    report["feature_importance"] = {
        "scope": "global gain, not per-request",
        "gain": {n: float(g) for n, g in zip(FEATURE_NAMES, gains, strict=True)},
    }
    report["status"] = "pilot" if len(usable) < PILOT_MIN_EXAMPLES else "trained"
    env = M.fit_envelope(x["train"].tolist(), margin=0.5)
    tau = taus["lightgbm"].tau
    sha = save_artifact(
        out_dir,
        {
            "status": report["status"],
            "model": lgbm.to_doc(),
            "scaler": scalers["lightgbm"].to_dict(),
            "tau": None if np.isinf(tau) else tau,
            "envelope": env.to_doc(),
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "vocab_sha256": vocab.sha256,
            "seed": seed,
            "train_rows": int(len(y["train"])),
            "usable_examples": len(usable),
            "dataset_sha256": _sha([(r["prompt_id"], r["prompt_sha256"], r["y"]) for r in usable]),
            "environment": report["environment"],
            "selected_model": "lightgbm",
            "selection_rule": "fixed in advance (lightgbm); never chosen on the test split",
        },
        vocab,
    )
    report["dataset_sha256"] = _sha([(r["prompt_id"], r["prompt_sha256"], r["y"]) for r in usable])
    report["vocab_sha256"] = vocab.sha256
    return _finish(report, out_dir, sha)


def _replay(
    p: np.ndarray,
    y: np.ndarray,
    rows: list[dict[str, Any]],
    c: dict[str, list[float]],
    tau: float,
    catch: float,
) -> dict[str, Any]:
    use = p >= tau
    cost = sum(
        (c["cs"][i] + (1 - y[i]) * catch * c["cx"][i]) if use[i] else c["cx"][i]
        for i in range(len(y))
    )
    quality = sum(
        (y[i] + (1 - y[i]) * catch * c["qx"][i]) if use[i] else c["qx"][i] for i in range(len(y))
    )
    return {
        "n": int(len(y)),
        "attempted_small": int(use.sum()),
        "cost_usd": cost,
        "quality_correct": quality,
        "quality_rate": quality / max(len(y), 1),
        "assumes_judge_catch_rate": catch,
    }


def _fixed_replay(
    y: np.ndarray, rows: list[dict[str, Any]], c: dict[str, list[float]]
) -> dict[str, Any]:
    n = len(y)
    return {
        "strong_only": {"cost_usd": sum(c["cx"]), "quality_rate": sum(c["qx"]) / max(n, 1)},
        "small_only": {
            "cost_usd": sum(c["cs"]),
            "quality_rate": float(y.sum()) / max(n, 1),
            "note": "no validator or judge: a wrong draft is served",
        },
        "n": n,
    }


def _per_task(
    model: M.ScoreModel,
    scaler: C.PlattScaler,
    x: np.ndarray,
    rows: list[dict[str, Any]],
    tau: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for task in sorted({r["task"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["task"] == task]
        p = np.array([scaler.apply(model.score(list(x[i]))) for i in ids])
        yt = np.array([rows[i]["y"] for i in ids], dtype=float)
        out[task] = {
            "n": len(ids),
            "positives": int(yt.sum()),
            "brier": C.brier(p, yt),
            "attempted_at_tau": int((p >= tau).sum()),
        }
    return out


def _print(report: dict[str, Any]) -> None:
    print("=" * 78 + f"\n{report['banner']}\n" + "=" * 78)
    print(
        f"status: {report['status']}  usable examples: {report['usable_examples']}  "
        f"excluded uncertain: {report['excluded_uncertain']}"
    )
    print(
        f"splits: {report['splits']['rows']}  families: {report['splits']['families']}  "
        f"disjoint: {report['splits']['families_disjoint']}"
    )
    print(f"label balance: {report['label_balance']}")
    if report.get("note"):
        print(f"NOTE: {report['note']}")
    for name, m in report["models"].items():
        t = m.get("test", m)
        ci = t["ci95"]
        print(
            f"[{name:11s}] test n={t['n']} pos={t['positives']} PR-AUC={t['pr_auc']} "
            f"AUROC={t['auroc']} Brier={t['brier']:.3f} "
            f"(CI {ci['brier']['lo']}..{ci['brier']['hi']}) "
            f"ECE={t['ece']:.3f} tau={m.get('tau')}"
        )
    if "baselines_replay_on_test" in report:
        print(f"replay on test: {json.dumps(report['baselines_replay_on_test'])}")
        print(f"per task (lightgbm, test): {json.dumps(report['per_task_lightgbm_test'])}")
        print(f"hashes: {report['hashes']}  dataset={report['dataset_sha256'][:16]}")
    print(
        "intervals above are bootstrap over families on a pilot-sized test set: treat as "
        "descriptive, not as evidence of routing quality."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=Path, default=ROOT / "data/splits/pilot_pairs.jsonl")
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/splits/pilot_prompts.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/router")
    ap.add_argument("--split-out", type=Path, default=ROOT / "data/splits/pilot_split.json")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument(
        "--judge-catch-rate",
        type=float,
        default=0.0,
        help="assumed share of wrong drafts the cascade catches; 0 until measured",
    )
    ap.add_argument("--quality-floor", type=float, default=0.98)
    ap.add_argument("--max-latency-ratio", type=float, default=1.5)
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.pairs.read_text(encoding="utf-8").splitlines() if line]
    texts = {
        r["prompt_id"]: r["prompt"]
        for r in (
            json.loads(line) for line in a.prompts.read_text(encoding="utf-8").splitlines() if line
        )
    }
    report = run(
        rows,
        texts,
        a.out,
        seed=a.seed,
        judge_catch_rate=a.judge_catch_rate,
        quality_floor_rel=a.quality_floor,
        max_latency_ratio=a.max_latency_ratio,
        split_out=a.split_out,
    )
    _print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
