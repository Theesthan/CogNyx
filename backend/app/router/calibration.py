"""Calibration, metrics and the cost-minimising threshold (PRD J03).

Platt scaling is the default. Isotonic regression is only eligible with enough calibration
samples; below ISOTONIC_MIN_SAMPLES it would overfit a step function to noise, so this module
never selects it and says so. Everything here is plain numpy and deterministic.

`fit_tau` must only ever be called with CALIBRATION rows. Tuning it on the held-out test set
would make every reported number optimistic; the training script enforces the split.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

ISOTONIC_MIN_SAMPLES = 1000
_RIDGE = 1e-3
_EPS = 1e-6
_MAX_LOGIT = math.log((1 - _EPS) / _EPS)


class CalibrationError(ValueError):
    """Calibration is not possible with the data given. Never papered over."""


def calibration_method(n_calibration: int) -> Literal["platt", "isotonic_eligible"]:
    return "isotonic_eligible" if n_calibration >= ISOTONIC_MIN_SAMPLES else "platt"


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit(p: float) -> float:
    q = min(max(p, _EPS), 1.0 - _EPS)
    return math.log(q / (1.0 - q))


@dataclass(frozen=True)
class PlattScaler:
    """p = sigmoid(a * z + b) on a real-valued score z (a logit, or any monotone score)."""

    a: float
    b: float

    def apply(self, z: float) -> float:
        t = max(min(self.a * z + self.b, _MAX_LOGIT), -_MAX_LOGIT)  # p stays inside (1e-6, 1-1e-6)
        return 1.0 / (1.0 + math.exp(-t))

    def to_dict(self) -> dict[str, float]:
        return {"a": self.a, "b": self.b}

    @classmethod
    def from_dict(cls, doc: dict[str, float]) -> PlattScaler:
        return cls(a=float(doc["a"]), b=float(doc["b"]))


def fit_platt(scores: ArrayLike, y: ArrayLike) -> PlattScaler:
    z = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(y, dtype=np.float64)
    n_pos = float(labels.sum())
    n_neg = float(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        msg = "Platt scaling needs both classes in the calibration set"
        raise CalibrationError(msg)
    # Platt's smoothed targets keep the fit finite under separation.
    target = np.where(labels > 0, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    x = np.column_stack([z, np.ones_like(z)])
    w = np.zeros(2)
    for _ in range(100):
        p = _sigmoid(x @ w)
        grad = x.T @ (p - target) + _RIDGE * w
        hess = (x * (p * (1 - p))[:, None]).T @ x + _RIDGE * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w = w - step
        if float(np.abs(step).max()) < 1e-10:
            break
    return PlattScaler(a=float(w[0]), b=float(w[1]))


# --- metrics -----------------------------------------------------------------


def _arr(x: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64)


def brier(p: ArrayLike, y: ArrayLike) -> float:
    return float(np.mean((_arr(p) - _arr(y)) ** 2))


def ece(p: ArrayLike, y: ArrayLike, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins. Descriptive on small n."""
    probs, labels = _arr(p), _arr(y)
    idx = np.minimum((probs * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.sum() / len(probs) * abs(probs[mask].mean() - labels[mask].mean())
    return float(total)


def _average_ranks(x: NDArray[np.float64]) -> NDArray[np.float64]:
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auroc(p: ArrayLike, y: ArrayLike) -> float:
    """Mann-Whitney AUROC with average ranks for ties. NaN when one class is absent."""
    probs, labels = _arr(p), _arr(y)
    n_pos = float(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(probs)
    return float((ranks[labels > 0].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(p: ArrayLike, y: ArrayLike) -> float:
    """Step-wise PR-AUC (average precision). NaN when there are no positives."""
    probs, labels = _arr(p), _arr(y)
    n_pos = float(labels.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-probs, kind="stable")
    sp, sy = probs[order], labels[order]
    last = np.r_[np.nonzero(np.diff(sp))[0], len(sp) - 1]
    tp = np.cumsum(sy)[last]
    precision = tp / (last + 1)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def confusion(p: ArrayLike, y: ArrayLike, threshold: float) -> dict[str, int]:
    pred = _arr(p) >= threshold
    pos = _arr(y) > 0
    return {
        "tp": int(np.sum(pred & pos)),
        "fp": int(np.sum(pred & ~pos)),
        "tn": int(np.sum(~pred & ~pos)),
        "fn": int(np.sum(~pred & pos)),
    }


def risk_coverage(p: ArrayLike, y: ArrayLike) -> list[tuple[float, float]]:
    """Attempt the most confident first. Risk is the failure rate among attempted rows."""
    probs, labels = _arr(p), _arr(y)
    order = np.argsort(-probs, kind="stable")
    fails = np.cumsum(1.0 - labels[order])
    n = len(probs)
    return [((k + 1) / n, float(fails[k] / (k + 1))) for k in range(n)]


# --- the threshold -----------------------------------------------------------


@dataclass(frozen=True)
class TauFit:
    tau: float  # inf means: never attempt the small model
    feasible: bool
    n: int
    expected_cost: float
    baseline_cost: float
    quality_retention: float
    latency_ratio: float


def fit_tau(
    p: Sequence[float],
    y: Sequence[float],
    cost_small: Sequence[float],
    cost_strong: Sequence[float],
    lat_small: Sequence[float],
    lat_strong: Sequence[float],
    strong_correct: Sequence[float],
    *,
    judge_catch_rate: float,
    quality_floor_rel: float,
    max_latency_ratio: float,
) -> TauFit:
    """Pick the cost-minimising tau on CALIBRATION rows, subject to a quality floor and a
    latency cap, both relative to always-strong over the same rows.

    Row i attempts the small model iff p_i >= tau. If the draft is wrong (y=0), the judge
    catches it with probability `judge_catch_rate` and the strong model then runs; otherwise
    the wrong draft is served (quality 0). The catch rate is an ASSUMPTION about the judge, not
    a measurement: pass 0.0 until the judge's false-accept rate has been measured. Ties on cost
    go to the higher (more conservative) tau. No feasible tau means tau = inf (all strong).
    """
    pa, ya = _arr(p), _arr(y)
    cs, cx = _arr(cost_small), _arr(cost_strong)
    ls, lx = _arr(lat_small), _arr(lat_strong)
    qx = _arr(strong_correct)
    n = len(pa)
    if n == 0:
        msg = "fit_tau needs at least one calibration row"
        raise CalibrationError(msg)
    k = judge_catch_rate
    small_cost = cs + (1 - ya) * k * cx
    small_quality = ya + (1 - ya) * k * qx
    small_lat = ls + (1 - ya) * k * lx
    base_cost, base_q, base_lat = float(cx.mean()), float(qx.mean()), float(lx.mean())

    def evaluate(tau: float) -> tuple[float, float, float]:
        use = pa >= tau
        return (
            float(np.where(use, small_cost, cx).mean()),
            float(np.where(use, small_quality, qx).mean()),
            float(np.where(use, small_lat, lx).mean()),
        )

    best: tuple[float, float, float, float] | None = None  # cost, -tau handled below
    for tau in sorted({float(v) for v in pa}, reverse=True):
        cost, quality, lat = evaluate(tau)
        if quality < quality_floor_rel * base_q - 1e-12 or lat > max_latency_ratio * base_lat:
            continue
        if best is None or cost < best[0] - 1e-12:
            best = (cost, quality, lat, tau)
    if best is None:
        return TauFit(float("inf"), False, n, base_cost, base_cost, 1.0, 1.0)
    cost, quality, lat, tau = best
    if cost >= base_cost - 1e-12:  # no candidate beats strong-only: do not attempt
        return TauFit(float("inf"), False, n, base_cost, base_cost, 1.0, 1.0)
    return TauFit(
        tau,
        True,
        n,
        cost,
        base_cost,
        quality / base_q if base_q > 0 else 1.0,
        lat / base_lat if base_lat > 0 else 1.0,
    )
