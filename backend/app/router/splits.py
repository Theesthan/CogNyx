"""Grouped, task-stratified train / calibration / test splits (PRD J03).

A random row split leaks: paraphrases and template siblings land on both sides and the test
score then measures memorisation. So the unit of assignment is a GROUP, never a row:

- the author's declared family (source, template) is the starting group;
- prompts whose token sets overlap above a Jaccard threshold are merged into one family,
  catching near-duplicates the author did not declare;
- each family goes wholly to train, calibration or test, stratified by task so every task
  with at least three families appears in all three splits.

Everything is seeded and deterministic. The merge is O(n^2) in prompts, fine for the
thousands this project collects, and it should be revisited before tens of thousands.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

from app.router.features import normalize_text, tokenize

SPLITS = ("train", "calibration", "test")
DEFAULT_FRACTIONS = (0.6, 0.2, 0.2)


def _token_set(text: str) -> frozenset[str]:
    return frozenset(t for t in tokenize(normalize_text(text).lower()) if t[0].isalnum())


def merge_near_duplicates(
    prompts: Sequence[str], groups: Sequence[str], threshold: float = 0.8
) -> list[str]:
    """Union declared groups whose prompts overlap by Jaccard >= threshold."""
    parent = {g: g for g in groups}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sets = [_token_set(p) for p in prompts]
    for i in range(len(prompts)):
        for j in range(i + 1, len(prompts)):
            union = len(sets[i] | sets[j])
            if union and len(sets[i] & sets[j]) / union >= threshold:
                a, b = find(groups[i]), find(groups[j])
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return [find(g) for g in groups]


def grouped_split(
    tasks: Sequence[str],
    groups: Sequence[str],
    seed: int,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> list[str]:
    """One split label per row. Rows sharing a group always share a split."""
    rng = random.Random(seed)  # noqa: S311 - reproducible shuffling, not security
    assigned: dict[str, str] = {}
    for task in sorted(set(tasks)):
        sizes: dict[str, int] = defaultdict(int)
        for t, g in zip(tasks, groups, strict=True):
            if t == task and g not in assigned:
                sizes[g] += 1
        names = sorted(sizes)
        rng.shuffle(names)
        total = sum(sizes.values())
        load = dict.fromkeys(SPLITS, 0)
        for i, name in enumerate(names):
            if i < len(SPLITS) and len(names) >= len(SPLITS):
                choice = SPLITS[i]  # guarantee presence in every split
            else:
                best = max(range(3), key=lambda k: fractions[k] * total - load[SPLITS[k]])
                choice = SPLITS[best]
            assigned[name] = choice
            load[choice] += sizes[name]
    return [assigned[g] for g in groups]
