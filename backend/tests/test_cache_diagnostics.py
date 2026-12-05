"""The prompt-cache diagnostic.

A controlled study of long-horizon agentic tasks found prompt caching worth 41 to 80% of
API cost, which is larger and far safer than anything model routing buys. The failure mode
is silent: one byte that changes per request (a timestamp, an unsorted tool list) voids the
whole cached prefix, nothing errors, and the bill simply stays high.

The gateway sees every request, so it can measure the hit rate and point at the byte. These
are pure functions over observations: no I/O, no model, no network.

Two project rules shape the output and are tested here. No number is reported without its
denominator, and an empty sample set returns no rate at all rather than a zero. And no raw
prompt text is exposed by default: the diagnostic reports WHERE a prefix diverged, and the
text only when an operator opts in.
"""

from __future__ import annotations

import pytest

from app.analytics.cache_diagnostics import (
    CacheObservation,
    cache_report,
    find_invalidators,
    normalize_prefix,
)

STABLE = "You are a helpful assistant.\nTools: [alpha, beta, gamma]\n"


def obs(
    rid: str,
    prefix: str = STABLE,
    input_tokens: int = 1000,
    cache_read: int = 0,
    model: str = "claude-sonnet-5-5",
) -> CacheObservation:
    return CacheObservation(
        request_id=rid,
        model_id=model,
        prefix=prefix,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
    )


# --- the report never invents a number ---------------------------------------


def test_an_empty_sample_reports_no_rate_rather_than_zero() -> None:
    report = cache_report([])
    assert report["n"] == 0
    assert report["hit_rate"]["value"] is None, "0/0 is not 0%"
    assert report["cached_input_tokens"] == 0


def test_the_hit_rate_carries_its_numerator_and_denominator() -> None:
    report = cache_report([obs("a", cache_read=900), obs("b", cache_read=0)])
    rate = report["hit_rate"]
    assert (rate["numerator"], rate["denominator"]) == (900, 2000)
    assert rate["value"] == pytest.approx(0.45)
    assert report["n"] == 2


def test_savings_are_modeled_only_for_a_priced_model() -> None:
    """Sonnet 5.5 input is $2.00/MTok and a cache read is $0.10/MTok, so each cached token
    saves $1.90/MTok. An unpriced model reports None, never 0.0."""
    priced = cache_report([obs("a", input_tokens=1000, cache_read=1_000_000)])
    assert priced["modeled_savings_usd"] == pytest.approx(1.90)
    unpriced = cache_report([obs("a", cache_read=500, model="some-local-model")])
    assert unpriced["modeled_savings_usd"] is None


def test_two_models_are_never_pooled_into_one_rate() -> None:
    """Prices and cache namespaces are per model. One blended rate would be meaningless."""
    report = cache_report(
        [obs("a", cache_read=500), obs("b", cache_read=0, model="claude-haiku-5-5")]
    )
    assert set(report["by_model"]) == {"claude-sonnet-5-5", "claude-haiku-5-5"}
    assert report["by_model"]["claude-sonnet-5-5"]["hit_rate"]["value"] == pytest.approx(0.5)


# --- the invalidator detector ------------------------------------------------


def test_a_timestamp_in_the_prefix_is_found_and_located() -> None:
    a = obs("a", prefix=f"Today is 2026-12-05T14:57:03Z.\n{STABLE}")
    b = obs("b", prefix=f"Today is 2026-12-05T14:58:11Z.\n{STABLE}")
    found = find_invalidators([a, b])
    assert len(found) == 1, found
    hit = found[0]
    assert hit.model_id == "claude-sonnet-5-5"
    assert hit.request_ids == ("a", "b")
    assert hit.first_difference_at == len("Today is 2026-12-05T14:5")
    assert hit.wasted_input_tokens == 1000, "the second request re-sent an uncacheable prefix"


def test_the_differing_text_is_withheld_unless_an_operator_opts_in() -> None:
    """No raw prompt text by default. The offset localizes the problem without exposing it."""
    a = obs("a", prefix="Session 11111 secret-topic\n" + STABLE)
    b = obs("b", prefix="Session 22222 secret-topic\n" + STABLE)
    private = find_invalidators([a, b])[0]
    assert private.excerpt_a is None and private.excerpt_b is None
    assert "secret-topic" not in repr(private)

    shown = find_invalidators([a, b], reveal_text=True)[0]
    assert shown.excerpt_a is not None and "11111" in shown.excerpt_a
    assert shown.excerpt_b is not None and "22222" in shown.excerpt_b


def test_a_stable_prefix_that_really_is_cached_is_not_flagged() -> None:
    assert find_invalidators([obs("a", cache_read=900), obs("b", cache_read=900)]) == []


def test_an_identical_prefix_that_never_caches_is_not_called_an_invalidator() -> None:
    """Identical bytes that still miss are a different problem (too short to cache, a cold
    TTL, a changing tool set upstream). Reporting it as a varying prefix would send the
    operator hunting for a byte that does not exist."""
    assert find_invalidators([obs("a"), obs("b")]) == []


def test_a_genuinely_different_prompt_is_not_an_invalidator() -> None:
    """Two unrelated system prompts SHOULD have different caches. Only prefixes that are
    the same but for a varying token count as a defect."""
    a = obs("a", prefix="You are a travel agent.")
    b = obs("b", prefix="You are a database administrator reviewing schemas.")
    assert find_invalidators([a, b]) == []


def test_normalization_masks_the_usual_suspects_only() -> None:
    assert normalize_prefix("run 5 at 2026-12-05T14:57:03Z") == normalize_prefix(
        "run 9 at 2026-12-05T14:58:11Z"
    )
    uuid_a = "id 3f2504e0-4f89-11d3-9a0c-0305e82c3301"
    uuid_b = "id 7a1b2c3d-4f89-11d3-9a0c-0305e82c3301"
    assert normalize_prefix(uuid_a) == normalize_prefix(uuid_b)
    assert normalize_prefix("You are a travel agent.") != normalize_prefix("You are a chef.")


def test_the_worst_offender_is_reported_first() -> None:
    cheap_a = obs("c1", prefix="v1 small\n" + STABLE, input_tokens=100)
    cheap_b = obs("c2", prefix="v2 small\n" + STABLE, input_tokens=100)
    costly_a = obs("x1", prefix="at 11:00 big\n" + STABLE, input_tokens=50_000)
    costly_b = obs("x2", prefix="at 12:00 big\n" + STABLE, input_tokens=50_000)
    found = find_invalidators([cheap_a, cheap_b, costly_a, costly_b])
    assert len(found) == 2
    assert found[0].wasted_input_tokens > found[1].wasted_input_tokens


# --- what is retained is capped at the choke point ---------------------------


def test_the_store_caps_the_text_it_retains() -> None:
    """At the default ring size, keeping prompts in full is roughly 15 MB of tenant system
    prompts held in memory. The store caps what it keeps, and does it on record so no
    caller can retain more by passing more."""
    from app.analytics.cache_diagnostics import CacheObservationStore

    store = CacheObservationStore(maxlen=10, head_chars=50)
    store.record(obs("a", prefix="X" * 10_000))
    kept = store.snapshot()[0]
    assert len(kept.prefix) == 50
    assert kept.prefix_digest, "the digest is of the FULL prefix, so detection still works"


def test_two_prefixes_differing_beyond_the_window_are_still_flagged() -> None:
    """Capping must not become a blind spot: identical heads with different full prefixes
    are still a varying prefix, reported with no offset rather than silently dropped."""
    from app.analytics.cache_diagnostics import CacheObservationStore

    store = CacheObservationStore(maxlen=10, head_chars=20)
    store.record(obs("a", prefix="SAME HEAD exactly..." + "tail-one"))
    store.record(obs("b", prefix="SAME HEAD exactly..." + "tail-two"))
    found = find_invalidators(store.snapshot())
    assert len(found) == 1, found
    assert found[0].first_difference_at is None
    assert found[0].request_ids == ("a", "b")


def test_a_difference_inside_the_window_still_reports_its_offset() -> None:
    from app.analytics.cache_diagnostics import CacheObservationStore

    store = CacheObservationStore(maxlen=10, head_chars=200)
    store.record(obs("a", prefix="Run 111. Be terse."))
    store.record(obs("b", prefix="Run 222. Be terse."))
    found = find_invalidators(store.snapshot())
    assert found[0].first_difference_at == len("Run ")


def test_identical_prefixes_are_still_not_an_invalidator_after_capping() -> None:
    from app.analytics.cache_diagnostics import CacheObservationStore

    store = CacheObservationStore(maxlen=10, head_chars=5)
    store.record(obs("a", prefix="SAME tail one"))
    store.record(obs("b", prefix="SAME tail one"))
    assert find_invalidators(store.snapshot()) == []
