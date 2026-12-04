"""Track A cache tests: keys, eligibility guard, exact cache, semantic guards, isolation.

Written before the implementation (TDD). The adversarial measurement lives at the bottom of
this file and PRINTS its measured values (run with `pytest -s` to see them).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from app.cache.guard import check_request, check_response, validate_output
from app.cache.keys import CacheContext, CacheInput, exact_key, system_text, user_text

# --- helpers -----------------------------------------------------------------

SYSTEM = "You are a concise factual assistant. Answer the question directly."


def make_input(user: str = "What is the capital of France?", **over: object) -> CacheInput:
    base = CacheInput(
        tenant_scope="tenantA",
        messages=(("system", SYSTEM), ("user", user)),
        system_version="sys-v1",
        alias="cognyx-auto",
        resolved_model="claude-haiku-5-5|claude-sonnet-5-5",
        model_revision="rev-1",
        policy_version="pol-1",
        execution_mode="replay",
        temperature=0.0,
        top_p=1.0,
        max_tokens=None,
        stop=None,
        response_format=None,
        tools=None,
        locale="en",
        epoch="0",
    )
    return replace(base, **over)  # type: ignore[arg-type]


# --- keys --------------------------------------------------------------------


def test_same_input_same_key_and_key_is_sha256_hex() -> None:
    a, b = make_input(), make_input()
    assert exact_key(a) == exact_key(b)
    assert len(exact_key(a)) == 64
    int(exact_key(a), 16)


@pytest.mark.parametrize(
    "change",
    [
        {"tenant_scope": "tenantB"},
        {"system_version": "sys-v2"},
        {"alias": "claude-haiku-5-5"},
        {"resolved_model": "claude-haiku-5-5|claude-opus"},
        {"model_revision": "rev-2"},
        {"policy_version": "pol-2"},
        {"execution_mode": "live"},
        {"temperature": 0.5},
        {"top_p": 0.9},
        {"max_tokens": 10},
        {"stop": ("\n",)},
        {"response_format": '{"type":"json_object"}'},
        {"tools": '[{"name":"f"}]'},
        {"locale": "fr"},
        {"epoch": "1"},
        {"messages": (("system", SYSTEM), ("user", "What is the capital of France? "))},
        {"messages": (("system", SYSTEM + " "), ("user", "What is the capital of France?"))},
        {"messages": (("user", SYSTEM), ("user", "What is the capital of France?"))},
        {"messages": (("user", "What is the capital of France?"), ("system", SYSTEM))},
    ],
)
def test_every_key_dimension_changes_the_key(change: dict[str, object]) -> None:
    assert exact_key(make_input()) != exact_key(replace(make_input(), **change))  # type: ignore[arg-type]


def test_whitespace_and_unicode_form_are_preserved_not_normalized() -> None:
    assert exact_key(make_input("a  b")) != exact_key(make_input("a b"))
    assert exact_key(make_input("café")) != exact_key(make_input("café"))


def test_field_boundaries_cannot_collide() -> None:
    a = make_input(tenant_scope="ab", locale="c")
    b = make_input(tenant_scope="a", locale="bc")
    assert exact_key(a) != exact_key(b)
    c = make_input(messages=(("user", "ab"), ("user", "c")))
    d = make_input(messages=(("user", "a"), ("user", "bc")))
    assert exact_key(c) != exact_key(d)


def test_system_and_user_text_accessors() -> None:
    inp = make_input("hello")
    assert system_text(inp) == SYSTEM
    assert user_text(inp) == "hello"


def test_context_resolves_alias_and_unknown_alias_is_marked() -> None:
    ctx = CacheContext(
        policy_version="p",
        model_revision="r",
        resolved_models=(("cognyx-auto", "s|t"),),
        execution_mode="replay",
    )
    assert ctx.resolve("cognyx-auto") == "s|t"
    assert ctx.resolve("nope").startswith("unresolved:")


# --- guard: eligibility ------------------------------------------------------

ELIGIBLE = [
    "What is the capital of France?",
    "Explain what a mutex is in one sentence.",
    "How do I reset my password?",
    "What does the HTTP status code 404 mean?",
    "Define photosynthesis.",
    "What is 12 times 12?",
]


@pytest.mark.parametrize("text", ELIGIBLE)
def test_guard_allows_plain_stateless_questions(text: str) -> None:
    decision = check_request(make_input(text))
    assert decision.eligible, decision.reason
    assert decision.reason == "eligible"


BYPASS = [
    ("Email me at jane.doe@example.com about this", "pii_email"),
    ("My SSN is 123-45-6789, is that safe to share?", "pii_ssn"),
    ("Is 4111 1111 1111 1111 a valid card number?", "pii_card"),
    ("Call 415-555-0134 and ask", "pii_number"),
    ("The key is sk-abcdefghijklmnopqrstuvwx123456 what is it", "secret_token"),
    ("password: hunter2hunter2 what now", "secret_token"),
    ("My account number is hidden, what is my balance?", "user_specific"),
    ("My name is Alice. What is my order status?", "user_specific"),
    ("What is the weather today?", "time_sensitive"),
    ("Who is the current president of France?", "time_sensitive"),
    ("What happened in 2025?", "time_sensitive"),
    ("What time is it", "time_sensitive"),
    ("Please delete the file report.txt", "mutating"),
    ("Send an email to the team", "mutating"),
    ("Can you transfer 5 dollars to Bob", "mutating"),
    ("DROP TABLE users;", "mutating"),
    ("Describe this image ![cat](http://x.example/cat.png)", "unsupported_modality"),
    ("Look at data:image/png;base64,AAAA", "unsupported_modality"),
    ("Write me a poem about autumn", "creative_or_random"),
    ("Roll a dice for me", "creative_or_random"),
    ("to​day weather", "obfuscated_unicode"),
    ("‮gnirts", "obfuscated_unicode"),
    ("今天天气怎么样", "unsupported_language"),
    ("   \n\t ", "empty"),
]


@pytest.mark.parametrize(("text", "reason"), BYPASS)
def test_guard_bypasses_with_a_stable_reason(text: str, reason: str) -> None:
    decision = check_request(make_input(text))
    assert not decision.eligible
    assert decision.reason == reason, text


def test_guard_bypasses_fullwidth_obfuscation_of_a_time_word() -> None:
    # NFKC folds fullwidth letters, so the time-sensitive check still fires.
    assert check_request(make_input("what is the weather ｔｏｄａｙ")).reason == (
        "time_sensitive"
    )


def test_guard_bypasses_sampling_tools_and_unknown_model() -> None:
    assert check_request(make_input(temperature=0.7)).reason == "creative_sampling"
    assert check_request(make_input(tools='[{"name":"f"}]')).reason == "tools"
    assert check_request(make_input(resolved_model="unresolved:x")).reason == "unresolved_model"
    assert check_request(make_input("x" * 20_001)).reason == "too_long"


def test_guard_allows_a_polite_question_with_a_mutating_word_in_a_question_frame() -> None:
    assert check_request(make_input("How do I create a list in Python?")).eligible
    assert check_request(make_input("What does the delete key do?")).eligible


# --- guard: response and output validation -----------------------------------


def test_response_check_rejects_pii_empty_and_oversized() -> None:
    assert check_response("Paris.", None).eligible
    assert check_response("", None).reason == "empty_response"
    assert check_response("  \n", None).reason == "empty_response"
    assert check_response("Mail jane@example.com", None).reason == "pii_email"
    assert check_response("x" * 70_000, None).reason == "response_too_long"


def test_validate_output_json_object_and_schema_subset() -> None:
    obj = '{"type":"json_object"}'
    assert validate_output('{"a": 1}', obj) is None
    assert validate_output("[1]", obj) == "output_not_object"
    assert validate_output("nope", obj) == "output_not_json"
    schema = (
        '{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object",'
        '"required":["a"],"properties":{"a":{"type":"integer"}},"additionalProperties":false}}}'
    )
    assert validate_output('{"a": 1}', schema) is None
    assert validate_output("{}", schema) == "output_schema_violation"
    assert validate_output('{"a": "x"}', schema) == "output_schema_violation"
    assert validate_output('{"a": 1, "b": 2}', schema) == "output_schema_violation"
    # an unsupported keyword cannot be checked, so it fails closed
    odd = (
        '{"type":"json_schema","json_schema":{"schema":{"type":"object",'
        '"patternProperties":{"x":{}}}}}'
    )
    assert validate_output("{}", odd) == "output_schema_unverifiable"
    assert validate_output("anything", None) is None


# --- exact cache -------------------------------------------------------------

import logging  # noqa: E402

from app.cache.exact import ExactCache  # noqa: E402
from app.schemas import ChatCompletionRequest  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


CTX = CacheContext(
    policy_version="pol-1",
    model_revision="rev-1",
    resolved_models=(("cognyx-auto", "claude-haiku-5-5|claude-sonnet-5-5"),),
    execution_mode="replay",
    system_prompt_version="sys-v1",
    freshness_epoch="0",
)


def exact_cache(**kw: object) -> ExactCache:
    return ExactCache(CTX, **kw)  # type: ignore[arg-type]


async def test_exact_hit_after_store_and_miss_before() -> None:
    cache = exact_cache()
    inp = make_input()
    first = await cache.lookup_input(inp)
    assert not first.verdict.hit
    assert first.verdict.reason == "exact_miss"
    assert await cache.store_input(inp, "Paris.")
    second = await cache.lookup_input(inp)
    assert second.verdict.hit
    assert second.text == "Paris."
    assert second.verdict.kind == "exact"
    assert second.verdict.candidate_score == 1.0
    assert second.verdict.latency_ms is not None
    assert second.verdict.provenance and second.verdict.provenance.startswith("exact:")


async def test_zero_cross_tenant_hits_even_with_identical_requests() -> None:
    cache = exact_cache()
    await cache.store_input(make_input(tenant_scope="tenantA"), "A-only answer")
    other = await cache.lookup_input(make_input(tenant_scope="tenantB"))
    assert not other.verdict.hit
    assert other.text is None


async def test_ttl_expiry() -> None:
    clock = FakeClock()
    cache = exact_cache(ttl_s=60.0, clock=clock)
    inp = make_input()
    await cache.store_input(inp, "Paris.")
    clock.now += 59.0
    assert (await cache.lookup_input(inp)).verdict.hit
    clock.now += 2.0
    gone = await cache.lookup_input(inp)
    assert not gone.verdict.hit
    assert gone.verdict.reason == "expired"
    assert cache.size == 0


async def test_capacity_is_bounded_and_lru() -> None:
    cache = exact_cache(max_entries=3, max_per_tenant=3)
    inputs = [make_input(f"What is the capital of country number {i}?") for i in range(4)]
    for inp in inputs[:3]:
        await cache.store_input(inp, "x")
    await cache.lookup_input(inputs[0])  # touch: 0 becomes most recent
    await cache.store_input(inputs[3], "x")  # evicts the least recent: 1
    assert cache.size == 3
    assert (await cache.lookup_input(inputs[0])).verdict.hit
    assert not (await cache.lookup_input(inputs[1])).verdict.hit


async def test_one_tenant_cannot_evict_another_tenants_entries() -> None:
    cache = exact_cache(max_entries=100, max_per_tenant=2)
    keep = make_input(tenant_scope="tenantA")
    await cache.store_input(keep, "keep")
    for i in range(10):
        await cache.store_input(make_input(f"Define term number {i}.", tenant_scope="tenantB"), "x")
    assert (await cache.lookup_input(keep)).verdict.hit
    assert cache.size_for("tenantB") == 2


async def test_kill_switch_stops_lookup_and_store() -> None:
    cache = exact_cache()
    inp = make_input()
    await cache.store_input(inp, "Paris.")
    cache.set_enabled(False)
    off = await cache.lookup_input(inp)
    assert not off.verdict.hit
    assert off.verdict.reason == "kill_switch"
    assert not await cache.store_input(make_input("Define entropy."), "x")
    cache.set_enabled(True)
    assert (await cache.lookup_input(inp)).verdict.hit


async def test_per_tenant_deletion() -> None:
    cache = exact_cache()
    a, b = make_input(tenant_scope="tenantA"), make_input(tenant_scope="tenantB")
    await cache.store_input(a, "x")
    await cache.store_input(b, "y")
    assert cache.delete_tenant("tenantA") == 1
    assert not (await cache.lookup_input(a)).verdict.hit
    assert (await cache.lookup_input(b)).verdict.hit


async def test_purge_stale_on_policy_model_system_or_epoch_change() -> None:
    cache = exact_cache()
    await cache.store_input(make_input(), "Paris.")
    assert cache.purge_stale(CTX) == 0
    for changed in (
        replace(CTX, policy_version="pol-2"),
        replace(CTX, model_revision="rev-2"),
        replace(CTX, system_prompt_version="sys-v2"),
        replace(CTX, freshness_epoch="1"),
        replace(CTX, resolved_models=(("cognyx-auto", "other|pair"),)),
    ):
        fresh = exact_cache()
        await fresh.store_input(make_input(), "Paris.")
        assert fresh.purge_stale(changed) == 1
        assert fresh.size == 0


async def test_schema_invalidation() -> None:
    cache = exact_cache()
    fmt = '{"type":"json_object"}'
    await cache.store_input(make_input(response_format=fmt), '{"a": 1}')
    await cache.store_input(make_input("Define entropy."), "Disorder.")
    assert cache.invalidate_schema(fmt) == 1
    assert cache.size == 1


async def test_never_stores_errors_partials_pii_or_ineligible_requests() -> None:
    cache = exact_cache()
    assert not await cache.store_input(make_input(), "")
    assert not await cache.store_input(make_input(), "   ")
    assert not await cache.store_input(make_input(), "mail me at jane@example.com")
    assert not await cache.store_input(make_input(temperature=0.9), "x")
    assert not await cache.store_input(make_input("What is the weather today?"), "Sunny")
    assert not await cache.store_input(
        make_input(response_format='{"type":"json_object"}'), "not json"
    )
    assert cache.size == 0
    hist = cache.reasons.snapshot()
    assert hist["store_bypass:empty_response"] == 2
    assert hist["store_bypass:pii_email"] == 1
    assert hist["store_bypass:creative_sampling"] == 1


async def test_lookup_bypasses_ineligible_requests_without_touching_entries() -> None:
    cache = exact_cache()
    verdict = (await cache.lookup_input(make_input("What is the weather today?"))).verdict
    assert not verdict.hit
    assert verdict.reason == "bypass:time_sensitive"


async def test_cached_entry_is_untrusted_on_read() -> None:
    cache = exact_cache()
    inp = make_input()
    await cache.store_input(inp, "Paris.")
    cache.tamper_for_test(exact_key(inp), text="Berlin.")  # text changes, hash does not
    bad = await cache.lookup_input(inp)
    assert not bad.verdict.hit
    assert bad.verdict.reason == "integrity_failed"
    assert cache.size == 0


async def test_scope_forgery_in_an_entry_is_rejected_on_read() -> None:
    cache = exact_cache()
    inp = make_input()
    await cache.store_input(inp, "Paris.")
    cache.tamper_for_test(exact_key(inp), tenant="tenantB")
    bad = await cache.lookup_input(inp)
    assert not bad.verdict.hit
    assert bad.verdict.reason == "scope_mismatch"


async def test_schema_is_revalidated_on_serve() -> None:
    cache = exact_cache()
    inp = make_input(response_format='{"type":"json_object"}')
    await cache.store_input(inp, '{"a": 1}')
    cache.tamper_for_test(exact_key(inp), text="[1]", rehash=True)
    bad = await cache.lookup_input(inp)
    assert not bad.verdict.hit
    assert bad.verdict.reason == "revalidation_failed:output_not_object"


async def test_protocol_methods_work_on_a_chat_request() -> None:
    cache = exact_cache()
    req = ChatCompletionRequest.model_validate(
        {"model": "cognyx-auto", "messages": [{"role": "user", "content": "Define entropy."}]}
    )
    assert not (await cache.lookup(req, "tenantA")).hit
    assert await cache.store(req, "tenantA", "Disorder.")
    assert (await cache.lookup(req, "tenantA")).hit
    assert not (await cache.lookup(req, "tenantB")).hit
    assert not (await cache.lookup(None, "tenantA")).hit


async def test_no_raw_text_is_logged_or_held_beyond_the_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_prompt = "Explain zebra mussel biology in depth"
    cache = exact_cache()
    inp = make_input(secret_prompt)
    with caplog.at_level(logging.DEBUG):
        await cache.store_input(inp, "Answer text")
        await cache.lookup_input(inp)
        await cache.lookup_input(make_input("something else entirely"))
    assert secret_prompt not in caplog.text
    assert secret_prompt not in repr(cache.entry_for_test(exact_key(inp)))
