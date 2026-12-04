"""Router models: a base-rate constant, a token-length heuristic, logistic regression and
LightGBM, each behind one tiny `score` surface returning a real-valued logit-like score.

Serialization is plain JSON. LightGBM travels as its native text dump (`model_to_string`),
never as a pickle: loading an untrusted pickle executes code, so there is no pickle path here
(PRD J03, "no unsafe serialized artifact loads").

A model's score only becomes a probability after `CalibratedModel` applies a Platt scaler
that was fit on the calibration split.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.router.calibration import PlattScaler, logit


class ScoreModel(Protocol):
    def score(self, x: Sequence[float]) -> float: ...

    def to_doc(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ConstantModel:
    """Base-rate baseline: the same probability for every request."""

    p: float

    def score(self, x: Sequence[float]) -> float:
        return logit(self.p)

    def to_doc(self) -> dict[str, Any]:
        return {"kind": "constant", "p": self.p}


@dataclass(frozen=True)
class TokenCountModel:
    """Heuristic baseline: the longer the prompt, the less likely the small model succeeds.
    Feature 0 is token_count. Only the sign of the relation is assumed; Platt scaling fits
    the rest."""

    def score(self, x: Sequence[float]) -> float:
        return -math.log1p(x[0])

    def to_doc(self) -> dict[str, Any]:
        return {"kind": "token_count"}


@dataclass(frozen=True)
class LinearModel:
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float

    def score(self, x: Sequence[float]) -> float:
        return self.intercept + sum(
            c * (v - m) / s for c, v, m, s in zip(self.coef, x, self.mean, self.scale, strict=True)
        )

    def to_doc(self) -> dict[str, Any]:
        return {
            "kind": "linear",
            "mean": self.mean,
            "scale": self.scale,
            "coef": self.coef,
            "intercept": self.intercept,
        }


class LightGbmModel:
    """LightGBM booster rebuilt from its text dump. Scores are raw margins (logits)."""

    def __init__(self, model_str: str) -> None:
        import lightgbm as lgb  # local import: the gateway can start without the trainer stack

        self._model_str = model_str
        self._booster = lgb.Booster(model_str=model_str)

    def score(self, x: Sequence[float]) -> float:
        return float(self._booster.predict([list(x)], raw_score=True, num_threads=1)[0])

    def to_doc(self) -> dict[str, Any]:
        return {"kind": "lightgbm_text", "model_str": self._model_str}


def model_from_doc(doc: dict[str, Any]) -> ScoreModel:
    kind = doc.get("kind")
    if kind == "constant":
        return ConstantModel(p=float(doc["p"]))
    if kind == "token_count":
        return TokenCountModel()
    if kind == "linear":
        return LinearModel(
            mean=[float(v) for v in doc["mean"]],
            scale=[float(v) for v in doc["scale"]],
            coef=[float(v) for v in doc["coef"]],
            intercept=float(doc["intercept"]),
        )
    if kind == "lightgbm_text":
        return LightGbmModel(model_str=str(doc["model_str"]))
    msg = f"unknown model kind {kind!r}: refusing to load"
    raise ValueError(msg)


@dataclass(frozen=True)
class CalibratedModel:
    base: ScoreModel
    scaler: PlattScaler

    def predict_proba(self, x: Sequence[float]) -> float:
        return self.scaler.apply(self.base.score(x))


# --- out-of-distribution envelope --------------------------------------------


@dataclass(frozen=True)
class Envelope:
    """Per-feature [lo, hi] seen in TRAIN, widened by `margin` times the observed range.

    A heuristic guard, not a density estimator: it flags requests that look unlike anything
    the router was fit on, so they go to the strong model instead of an extrapolated score.
    """

    lo: list[float]
    hi: list[float]
    margin: float

    def violations(self, x: Sequence[float]) -> int:
        count = 0
        for v, lo, hi in zip(x, self.lo, self.hi, strict=True):
            slack = self.margin * (hi - lo)
            if v < lo - slack or v > hi + slack:
                count += 1
        return count

    def to_doc(self) -> dict[str, Any]:
        return {"lo": self.lo, "hi": self.hi, "margin": self.margin}

    @classmethod
    def from_doc(cls, doc: dict[str, Any]) -> Envelope:
        return cls(
            lo=[float(v) for v in doc["lo"]],
            hi=[float(v) for v in doc["hi"]],
            margin=float(doc["margin"]),
        )


def fit_envelope(rows: Sequence[Sequence[float]], margin: float = 0.5) -> Envelope:
    cols = list(zip(*rows, strict=True))
    return Envelope(lo=[min(c) for c in cols], hi=[max(c) for c in cols], margin=margin)
