"""Statistics helpers behind every published rate (honest-metrics rule)."""

from __future__ import annotations

import math

import pytest

from app.analytics.stats import Rate, bootstrap_ci, quantile_summary, rate, wilson_interval


def test_wilson_interval_known_value() -> None:
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3)
    assert high == pytest.approx(0.9433, abs=1e-3)


def test_wilson_interval_zero_successes_is_not_a_point_mass() -> None:
    low, high = wilson_interval(0, 50)
    assert low == pytest.approx(0.0, abs=1e-9)
    assert 0.05 < high < 0.10  # "zero observed" never means zero risk


def test_rate_carries_numerator_denominator_and_ci() -> None:
    r = rate(3, 12)
    assert isinstance(r, Rate)
    assert (r.numerator, r.denominator, r.n) == (3, 12, 12)
    assert r.value == pytest.approx(0.25)
    assert r.ci_low is not None and r.ci_high is not None
    assert r.ci_low < 0.25 < r.ci_high


def test_rate_with_empty_denominator_has_no_value() -> None:
    r = rate(0, 0)
    assert r.value is None and r.ci_low is None and r.ci_high is None


def test_quantile_summary_flags_small_samples_as_descriptive() -> None:
    q = quantile_summary([float(i) for i in range(1, 51)])
    assert q.n == 50
    assert q.p50 == pytest.approx(25.0)
    assert q.descriptive_only is True  # p99 on n=50 is descriptive only


def test_quantile_summary_empty_has_no_numbers() -> None:
    q = quantile_summary([])
    assert q.n == 0 and q.p50 is None and q.p95 is None and q.p99 is None


def test_quantile_summary_large_sample_is_not_descriptive() -> None:
    q = quantile_summary([float(i) for i in range(1, 1001)])
    assert q.descriptive_only is False
    assert q.p99 == pytest.approx(990.0)


def test_bootstrap_ci_is_seeded_and_brackets_the_mean() -> None:
    data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    stat = lambda xs: sum(xs) / len(xs)  # noqa: E731
    a = bootstrap_ci(data, stat, seed=7, resamples=500)
    b = bootstrap_ci(data, stat, seed=7, resamples=500)
    assert a == b
    assert a is not None
    assert a[0] < 4.5 < a[1]


def test_bootstrap_ci_none_for_tiny_samples() -> None:
    assert bootstrap_ci([1.0], lambda xs: xs[0], seed=1) is None
    assert not math.isnan(wilson_interval(1, 2)[0])
