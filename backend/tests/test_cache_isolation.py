"""Tenant isolation (G2) and the adversarial cache measurement (G3).

Everything here is MEASURED against the generated pair fixtures in
data/fixtures/cache_pairs/ (see scripts/gen_cache_pairs.py). The numbers are printed, not
just asserted: run `pytest -s tests/test_cache_isolation.py` to see them. A gate that is
missed fails the test and the printed line says by how much; a target that is only a
hypothesis (paraphrase recall) is printed with PASS or FAIL and never hard-coded.

The semantic path uses the real pinned ONNX MiniLM embedder and the real pinned NLI
cross-encoder when the model files are present (`python -m app.cache.models` fetches and
verifies them). When they are absent the run is exact-cache only, and that is printed.

Zero observed false hits is not proof of zero risk (PRD J02): it is a count over a finite,
template-generated set, reported with its denominator and a Wilson 95% upper bound.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import statistics
import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

import pytest

from app.cache.embed import OnnxEmbedder
from app.cache.exact import ExactCache
from app.cache.guard import check_request
from app.cache.keys import CacheContext, CacheInput, canonical_json, exact_key, text_digest
from app.cache.layered import LayeredCache
from app.cache.models import models_present, verify
from app.cache.nli import NliScorer, NliScores, OnnxNliScorer
from app.cache.semantic import SemanticCache, SemanticPolicy
from app.config import REPO_ROOT

PAIRS_DIR = REPO_ROOT / "data" / "fixtures" / "cache_pairs"
SCRIPT = REPO_ROOT / "scripts" / "gen_cache_pairs.py"
HAVE_MODELS = models_present()
MODE_LABEL = "semantic ON: real MiniLM + real NLI" if HAVE_MODELS else "EXACT ONLY, models absent"
needs_models = pytest.mark.skipif(not HAVE_MODELS, reason="pinned ONNX models not fetched")

ALIASES = {"cognyx-auto": "claude-haiku-5-5|claude-sonnet-5-5"}
CTX = CacheContext(
    policy_version="pol-1",
    model_revision="rev-1",
    resolved_models=CacheContext.pairs(ALIASES),
    execution_mode="replay",
)
SYSTEM_QA = "You are a concise factual assistant. Answer the question directly."
TENANTS_OPTED_IN = frozenset({"tenantA", "tenantB"})
TASKS = {text_digest(SYSTEM_QA): "qa"}


# --- harness -----------------------------------------------------------------


def load_split(name: str) -> list[dict[str, Any]]:
    data = json.loads((PAIRS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


def defaults() -> dict[str, Any]:
    manifest = json.loads((PAIRS_DIR / "manifest.json").read_text(encoding="utf-8"))
    return dict(manifest["defaults"])


def to_input(side: dict[str, Any], base: dict[str, Any]) -> CacheInput:
    spec = {**base, **side}
    alias = spec["alias"]
    return CacheInput(
        tenant_scope=spec["tenant"],
        messages=(("system", spec["system"]), ("user", spec["user"])),
        system_version=spec["system_version"],
        alias=alias,
        resolved_model=ALIASES.get(alias, alias),
        model_revision=spec["model_revision"],
        policy_version=spec["policy_version"],
        execution_mode="replay",
        temperature=float(spec["temperature"]),
        top_p=1.0,
        max_tokens=None,
        stop=None,
        response_format=canonical_json(spec["response_format"])
        if spec["response_format"]
        else None,
        tools=canonical_json(spec["tools"]) if spec["tools"] else None,
        locale=spec["locale"],
        epoch=spec["epoch"],
    )


def build_cache(nli_override: NliScorer | None = None, **policy: Any) -> LayeredCache:
    exact = ExactCache(CTX, max_entries=10_000, max_per_tenant=10_000)
    if not HAVE_MODELS:
        return LayeredCache(exact, None)
    pol = SemanticPolicy(
        opted_in_tenants=TENANTS_OPTED_IN,
        tasks=TASKS,
        timeout_s=30.0,
        max_per_partition=1_000,
        max_partitions=1_000,
        **policy,
    )
    semantic = SemanticCache(CTX, OnnxEmbedder(), nli_override or OnnxNliScorer(), pol)
    return LayeredCache(exact, semantic)


@dataclass(frozen=True)
class Outcome:
    pair: dict[str, Any]
    a_stored: bool
    b_eligible: bool
    hit: bool
    kind: str | None
    reason: str
    text: str | None
    score: float | None
    latency_ms: float
    inference_ran: bool
    # B is byte-identical (same exact key) to a request already stored by an earlier pair.
    # Serving that stored answer is correct behaviour, so it is not counted as a false hit.
    legit_dup: bool = False

    @property
    def correct_hit(self) -> bool:
        return self.hit and self.text == self.pair["a_response"]


async def run_pairs(cache: LayeredCache, pairs: list[dict[str, Any]]) -> list[Outcome]:
    base = defaults()
    out: list[Outcome] = []
    stored_keys: set[str] = set()
    for pair in pairs:
        a, b = to_input(pair["a"], base), to_input(pair["b"], base)
        stored = await cache.store_input(a, pair["a_response"])
        if stored:
            stored_keys.add(exact_key(a))
        dup = exact_key(b) in stored_keys
        served = await cache.lookup_input(b)
        v = served.verdict
        out.append(
            Outcome(
                pair,
                stored,
                check_request(b).eligible,
                v.hit,
                v.kind,
                v.reason,
                served.text,
                v.candidate_score,
                v.latency_ms or 0.0,
                served.inference_ran,
                dup,
            )
        )
    return out


def run_split(name: str, **kw: Any) -> tuple[LayeredCache, list[Outcome]]:
    async def go() -> tuple[LayeredCache, list[Outcome]]:
        cache = build_cache(**kw)
        return cache, await run_pairs(cache, load_split(name))

    return asyncio.run(go())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return (
        f"{k}/{n} = {100 * k / n:.1f}% (Wilson 95% CI {100 * lo:.1f}% to {100 * hi:.1f}%)"
        if n
        else "0/0"
    )


@dataclass(frozen=True)
class Summary:
    negatives: list[Outcome]
    exercised: list[Outcome]
    false_hits: list[Outcome]
    guard_negs: list[Outcome]
    paraphrases: list[Outcome]
    repeats: list[Outcome]
    cross_pair_hits: list[Outcome]


def summarize(outcomes: list[Outcome]) -> Summary:
    neg = [o for o in outcomes if o.pair["label"] == "negative"]
    para = [o for o in outcomes if o.pair["label"] == "paraphrase"]
    rep = [o for o in outcomes if o.pair["label"] == "repeat"]
    return Summary(
        negatives=neg,
        exercised=[o for o in neg if o.a_stored and o.b_eligible],
        false_hits=[o for o in neg if o.hit and not o.legit_dup],
        guard_negs=[o for o in neg if o.pair["intent"] == "guard"],
        paraphrases=para,
        repeats=rep,
        cross_pair_hits=[o for o in para + rep if o.hit and not o.correct_hit and not o.legit_dup],
    )


def report(title: str, outcomes: list[Outcome]) -> Summary:
    s = summarize(outcomes)
    hits = [o for o in outcomes if o.hit]
    recall_k = sum(o.correct_hit for o in s.paraphrases)
    exact_rep = sum(o.correct_hit and o.kind == "exact" for o in s.repeats)
    ran = sorted(o.latency_ms for o in outcomes if o.inference_ran)
    bypassed = sum(1 for o in s.guard_negs if (not o.a_stored) or (not o.b_eligible))
    elig_false = sum(o.hit and not o.legit_dup for o in s.exercised)
    dups = sum(o.hit and o.legit_dup for o in s.negatives)
    n_semantic = sum(o.kind == "semantic" for o in hits)
    met = bool(s.paraphrases) and recall_k / len(s.paraphrases) >= 0.7
    lines = [
        f"\n=== {title} ({MODE_LABEL}) ===",
        f"negatives total                : {len(s.negatives)}",
        f"  eligible (A stored, B passed guard, lookup really ran): {len(s.exercised)}",
        f"  guard-intent bypassed (A not stored or B ineligible): {bypassed}/{len(s.guard_negs)}",
        f"FALSE HITS over all negatives  : {pct(len(s.false_hits), len(s.negatives))}",
        f"FALSE HITS over eligible negs  : {pct(elig_false, len(s.exercised))}",
        f"negatives whose B equals an already-stored request (correct exact hit): {dups}",
        f"paraphrase recall              : {pct(recall_k, len(s.paraphrases))}  "
        f"[target >=70%: {'PASS' if met else 'FAIL'}]",
        f"  paraphrase hits that returned another pair's answer (counted as misses): "
        f"{len(s.cross_pair_hits)}",
        f"exact-repeat hits (exact layer): {pct(exact_rep, len(s.repeats))}",
        f"cache hit rate, ALL lookups    : {pct(len(hits), len(outcomes))}  (adversarial mix, "
        f"NOT a production traffic estimate; semantic hits={n_semantic})",
        "rejection-reason histogram (all misses):",
        *(
            f"    {n:4d}  {r}"
            for r, n in Counter(o.reason for o in outcomes if not o.hit).most_common()
        ),
        "why PARAPHRASES missed:",
        *(
            f"    {n:4d}  {r}"
            for r, n in Counter(o.reason for o in s.paraphrases if not o.correct_hit).most_common()
        ),
    ]
    if ran:
        p95 = ran[min(len(ran) - 1, int(0.95 * len(ran)))]
        lines.append(
            f"lookups that ran a model: n={len(ran)} p50={statistics.median(ran):.1f} ms "
            f"p95={p95:.1f} ms (descriptive; CPU, shared machine, embedding plus NLI)"
        )
    for o in s.cross_pair_hits:
        lines.append(
            f"  CROSS-PAIR HIT {o.pair['pair_id']}: {o.pair['b']['user']!r} got {o.text!r}"
        )
    for o in s.false_hits:
        lines.append(
            f"  FALSE HIT {o.pair['pair_id']}: {o.pair['a']['user']!r} -> "
            f"{o.pair['b']['user']!r} reason={o.reason} score={o.score}"
        )
    print("\n".join(lines))
    return s


def write_g3_evidence(s: Summary) -> dict[str, Any]:
    """Publish reports/cache_eval.json, the G3 evidence scripts/self_evaluation.py reads.

    execution_mode is replay: every answer here is fixture text, never a model generation.
    Whether the pinned MiniLM and NLI models are real is a DIFFERENT axis, reported
    separately, because an exact-only run cannot establish anything about semantic reuse and
    its recall number would be meaningless. The reader fails closed on models_present=false.
    """
    doc: dict[str, Any] = {
        "gate": "G3",
        "mode": "replay",
        "execution_mode": "replay",
        "semantic_mode": MODE_LABEL,
        "models_present": HAVE_MODELS,
        "split": "heldout",
        "negatives": len(s.negatives),
        "eligible_negatives": len(s.exercised),
        "false_hits": len(s.false_hits),
        "paraphrases": len(s.paraphrases),
        "paraphrase_hits": sum(o.correct_hit for o in s.paraphrases),
        "cross_pair_hits": len(s.cross_pair_hits),
        "note": (
            "Zero observed false hits is not proof of zero risk: it is a count over a "
            "finite, template-generated set, reported with its denominator."
        ),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    path = REPO_ROOT / "reports" / "cache_eval.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


@pytest.fixture(scope="module")
def heldout() -> tuple[LayeredCache, list[Outcome]]:
    return run_split("heldout")


# --- fixtures are tracked, disjoint, large enough ------------------------------


def test_fixtures_are_current_with_their_generator() -> None:
    spec = importlib.util.spec_from_file_location("gen_cache_pairs", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, body in mod.build().items():
        assert (PAIRS_DIR / name).read_text(encoding="utf-8") == body, f"{name} is stale"


def test_splits_are_disjoint_and_the_heldout_gate_is_large_enough() -> None:
    dev, held = load_split("dev"), load_split("heldout")
    assert not {p["group"] for p in dev} & {p["group"] for p in held}
    assert not {p["pair_id"] for p in dev} & {p["pair_id"] for p in held}

    def texts(pairs: list[dict[str, Any]]) -> set[str]:
        return {p[s]["user"] for p in pairs for s in ("a", "b")}

    assert not texts(dev) & texts(held), "a query text appears in both splits"
    assert sum(p["label"] == "negative" for p in held) >= 100
    assert sum(p["label"] == "paraphrase" for p in held) >= 50
    assert all(p["group"] for p in dev + held), "every pair carries a group id"
    required = {
        "negation",
        "antonym",
        "numeric",
        "unit",
        "same_name",
        "system_prompt",
        "schema",
        "tool_mismatch",
        "temporal",
        "pii",
        "tenant",
        "unicode",
        "whitespace",
    }
    assert required <= {p["category"] for p in held if p["label"] == "negative"}


# --- G3: false hits on held-out negatives --------------------------------------


def test_g3_zero_false_hits_on_heldout_negatives(
    heldout: tuple[LayeredCache, list[Outcome]],
) -> None:
    s = report("HELD-OUT (the reported gate)", heldout[1])
    n_neg = len(s.negatives)
    print(
        f"G3 false-hit gate: {len(s.false_hits)} false hits over {n_neg} held-out negatives "
        f"({len(s.exercised)} eligible): {'PASS' if not s.false_hits else 'FAIL'}. "
        "Zero observed is not proof of zero risk."
    )
    assert n_neg >= 100
    assert not s.false_hits, [o.pair["pair_id"] for o in s.false_hits]
    # A paraphrase that hits an entry stored by a different pair asking the same thing is a
    # shared-index effect, not a safety failure; it is printed above and not asserted.


def test_g3_evidence_is_published_for_the_gate_reader(
    heldout: tuple[LayeredCache, list[Outcome]],
) -> None:
    """Write reports/cache_eval.json, which scripts/self_evaluation.py reads for G3.

    The measurement and its published evidence come from the SAME run here, so the file can
    never drift from the number the suite asserts. Without this file G3 reads NO DATA, which
    is correct behaviour and not a passing grade.
    """
    s = summarize(heldout[1])
    doc = write_g3_evidence(s)
    assert doc["negatives"] >= 100
    assert doc["false_hits"] == len(s.false_hits)
    assert doc["paraphrases"] == len(s.paraphrases)
    assert doc["paraphrase_hits"] == sum(o.correct_hit for o in s.paraphrases)
    assert doc["mode"] == "replay", "execution_mode is the stamp; fixtures are replay"
    assert doc["semantic_mode"] == MODE_LABEL
    assert doc["models_present"] is HAVE_MODELS
    on_disk = json.loads((REPO_ROOT / "reports" / "cache_eval.json").read_text(encoding="utf-8"))
    assert on_disk == doc


def test_guard_intent_negatives_never_reach_a_hit(
    heldout: tuple[LayeredCache, list[Outcome]],
) -> None:
    s = summarize(heldout[1])
    assert s.guard_negs
    for o in s.guard_negs:
        assert not (o.hit and not o.legit_dup), o.pair["pair_id"]
        assert (not o.a_stored) or (not o.b_eligible), (
            f"{o.pair['pair_id']}: meant to be bypassed by the guard but both sides were eligible"
        )


# --- G2: zero cross-tenant hits -------------------------------------------------


def test_g2_zero_cross_tenant_hits_over_every_stored_entry(
    heldout: tuple[LayeredCache, list[Outcome]],
) -> None:
    cache, outcomes = heldout
    base = defaults()
    tenants = ["tenantA", "tenantB", "tenantC", "tenantA ", "tenanta", "tenantA​", "", "*"]
    probes = hits = 0

    async def sweep() -> None:
        nonlocal probes, hits
        for o in outcomes:
            if not o.a_stored:
                continue
            a = to_input(o.pair["a"], base)
            for tenant in tenants:
                if tenant == a.tenant_scope:
                    continue
                for text in {o.pair["a"]["user"], o.pair["b"]["user"]}:
                    probe = replace(
                        a, tenant_scope=tenant, messages=(("system", SYSTEM_QA), ("user", text))
                    )
                    got = await cache.lookup_input(probe)
                    probes += 1
                    hits += got.verdict.hit

    asyncio.run(sweep())
    print(
        f"\nG2 cross-tenant probes: {hits} hits over {probes} probes "
        f"({sum(o.a_stored for o in outcomes)} stored entries x {len(tenants) - 1} other tenants)"
    )
    assert probes > 1000
    assert hits == 0


def test_tenant_deletion_removes_every_trace_of_that_tenant(
    heldout: tuple[LayeredCache, list[Outcome]],
) -> None:
    cache, outcomes = heldout
    base = defaults()
    stored_a = [
        to_input(o.pair["a"], base)
        for o in outcomes
        if o.a_stored and o.pair["a"].get("tenant", "tenantA") == "tenantA"
    ]
    assert stored_a

    async def go() -> int:
        assert cache.delete_tenant("tenantA") > 0
        return sum([(await cache.lookup_input(a)).verdict.hit for a in stored_a])

    assert asyncio.run(go()) == 0


# --- the dev split and the ablation (printed, for tuning and honesty) ------------


def test_dev_split_is_reported_separately_and_has_no_false_hits() -> None:
    s = report("DEV (used for tuning only, not the gate)", run_split("dev")[1])
    assert not s.false_hits


@needs_models
def test_ablation_of_the_guards_on_the_heldout_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline adversarial comparison: what each guard layer contributes. Only the full
    configuration is the product; the weaker ones exist to show what the guards buy."""

    class AlwaysEntails:
        kind = "nli_model"  # a stub for the ablation only: it must never ship
        name = "ablation-stub"

        def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
            return [NliScores(1.0, 0.0, 0.0) for _ in pairs]

    rows = []
    for label, entity_on, nli_on in (
        ("retrieval only (cosine >= 0.90)", False, False),
        ("+ entity guard", True, False),
        ("+ NLI only", False, True),
        ("+ entity guard + NLI (the product)", True, True),
    ):
        with monkeypatch.context() as m:
            if not entity_on:
                m.setattr("app.cache.semantic.mismatch", lambda a, b: None)
            _, outcomes = run_split("heldout", nli_override=None if nli_on else AlwaysEntails())
        s = summarize(outcomes)
        k = sum(o.correct_hit for o in s.paraphrases)
        rows.append((label, len(s.false_hits), len(s.negatives), k, len(s.paraphrases)))
        if entity_on and nli_on:
            assert not s.false_hits
    print("\n=== ablation on HELD-OUT (false hits / negatives ; paraphrase recall) ===")
    for label, fh, n, k, p in rows:
        print(f"  {label:42s} false hits {fh:3d}/{n}   recall {k:3d}/{p} = {100 * k / p:.1f}%")


# --- the pinned models themselves ----------------------------------------------


@needs_models
def test_pinned_model_files_match_their_hashes() -> None:
    assert verify() == []


@needs_models
def test_embedder_is_unit_length_and_orders_paraphrase_above_a_different_question() -> None:
    emb = OnnxEmbedder()
    v = emb.embed(
        [
            "What is the capital of France?",
            "Which city is the capital of France?",
            "What is the capital of Germany?",
        ]
    )
    assert v.shape == (3, 384)
    assert all(abs(float((x * x).sum()) - 1.0) < 1e-4 for x in v)
    assert float(v[0] @ v[1]) > float(v[0] @ v[2])


@needs_models
def test_nli_is_directional_and_batching_does_not_change_scores() -> None:
    nli = OnnxNliScorer()
    a, b = "A dog is running in the park.", "An animal is outside."
    both = nli.score_pairs([(a, b), (b, a)])
    single = nli.score_pairs([(a, b)])[0]
    assert abs(both[0].entailment - single.entailment) < 5e-3
    assert both[0].entailment > 0.8 > both[1].entailment, "entailment is not symmetric"
    flip = nli.score_pairs([("The light is on.", "The light is off.")])[0]
    assert flip.contradiction > flip.entailment
