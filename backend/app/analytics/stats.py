"""Small, pure statistics helpers. Every published rate goes through here so it always
ships numerator, denominator, sample count and a 95% interval (honest-metrics rule)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Z95 = 1.959963984540054

# A p99 needs about ten observations in the tail to mean anything: below this sample
# size the quantile is reported but labeled descriptive only.
P99_MIN_SAMPLES = 1000


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    """Wilson score interval. Behaves for 0/n and n/n, which the normal approximation
    does not, and "zero observed" must never read as zero risk."""
    if n <= 0:
        msg = "wilson_interval needs n > 0"
        raise ValueError(msg)
    p = successes / n
    denom = 1 + Z95**2 / n
    centre = (p + Z95**2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Rate:
    numerator: int
    denominator: int
    n: int
    value: float | None
    ci_low: float | None
    ci_high: float | None


def rate(numerator: int, denominator: int) -> Rate:
    """An empty denominator yields no value at all: never 0.0, never a gauge."""
    if denominator <= 0:
        return Rate(numerator, denominator, 0, None, None, None)
    low, high = wilson_interval(numerator, denominator)
    return Rate(numerator, denominator, denominator, numerator / denominator, low, high)


@dataclass(frozen=True)
class Quantiles:
    n: int
    p50: float | None
    p95: float | None
    p99: float | None
    descriptive_only: bool


def _nearest_rank(ordered: Sequence[float], q: float) -> float:
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]


def quantile_summary(samples: Sequence[float]) -> Quantiles:
    if not samples:
        return Quantiles(0, None, None, None, True)
    ordered = sorted(samples)
    return Quantiles(
        n=len(ordered),
        p50=_nearest_rank(ordered, 0.50),
        p95=_nearest_rank(ordered, 0.95),
        p99=_nearest_rank(ordered, 0.99),
        descriptive_only=len(ordered) < P99_MIN_SAMPLES,
    )


def bootstrap_ci(
    data: Sequence[float],
    statistic: Callable[[Sequence[float]], float],
    *,
    seed: int,
    resamples: int = 2000,
) -> tuple[float, float] | None:
    """Percentile bootstrap, seeded so a report is reproducible. None below 2 samples."""
    if len(data) < 2:
        return None
    rng = random.Random(seed)  # noqa: S311 - statistics, not security
    n = len(data)
    stats = sorted(
        statistic([data[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples)
    )
    low = stats[int(0.025 * (resamples - 1))]
    high = stats[int(math.ceil(0.975 * (resamples - 1)))]
    return low, high
