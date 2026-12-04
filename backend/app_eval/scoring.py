"""Aggregation and uncertainty for the held-out evaluation.

Every number this module produces carries its sample count, because a score without
a denominator is not a result (.claude/rules/honest-metrics.md).
"""

from __future__ import annotations

import random
from typing import Any


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Micro, macro and per-task scores.

    A row whose status is not "ok" scores whatever it scored, normally 0.0, and is
    still counted. Dropping failures would quietly raise the average, which is the
    most common way a routing benchmark lies.
    """
    if not rows:
        return {"n": 0, "micro": None, "macro": None, "per_task": {}, "failures": 0}
    per_task: dict[str, list[float]] = {}
    for row in rows:
        per_task.setdefault(str(row["task"]), []).append(float(row["score"]))
    task_means = {task: sum(v) / len(v) for task, v in per_task.items()}
    all_scores = [float(r["score"]) for r in rows]
    return {
        "n": len(rows),
        "micro": sum(all_scores) / len(all_scores),
        "macro": sum(task_means.values()) / len(task_means),
        "per_task": {t: {"score": m, "n": len(per_task[t])} for t, m in task_means.items()},
        "failures": sum(1 for r in rows if str(r.get("status", "ok")) != "ok"),
    }


def paired_bootstrap_ci(
    a: list[float],
    b: list[float],
    iterations: int = 2000,
    seed: int = 20261204,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """A percentile CI for mean(a) - mean(b) over the SAME items.

    Paired, because the two systems answered identical prompts: treating them as
    independent samples would overstate the interval.
    """
    if len(a) != len(b):
        msg = f"paired bootstrap needs equal lengths, got {len(a)} and {len(b)}"
        raise ValueError(msg)
    if not a:
        return (0.0, 0.0)
    # A seeded PRNG is the requirement here: the PRD demands a reproducible interval.
    # Nothing cryptographic depends on it.
    rng = random.Random(seed)  # noqa: S311
    size = len(a)
    diffs: list[float] = []
    for _ in range(iterations):
        picks = [rng.randrange(size) for _ in range(size)]
        diffs.append(sum(a[i] - b[i] for i in picks) / size)
    diffs.sort()
    tail = (1.0 - confidence) / 2.0
    low = diffs[int(tail * (iterations - 1))]
    high = diffs[int((1.0 - tail) * (iterations - 1))]
    return (low, high)


def quality_retention(cognyx: float, strong: float) -> float | None:
    """Q_cognyx / Q_strong. Undefined on a zero baseline rather than infinite."""
    if strong == 0:
        return None
    return cognyx / strong


def absolute_loss_pp(cognyx: float, strong: float) -> float:
    """Percentage points lost against the strong-only baseline."""
    return (strong - cognyx) * 100.0
