"""Track A cache unit tests: keys, eligibility guard, exact cache, entity guard, semantic
guards (with deterministic fake models) and the layered cache.

Written before the implementation (TDD). The adversarial measurement and the tenant
isolation proofs live in test_cache_isolation.py.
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
    assert check_request(make_input("what is the weather ｔｏｄａｙ")).reason == ("time_sensitive")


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


# --- entity guard ------------------------------------------------------------

from app.cache.entities import extract, mismatch  # noqa: E402


def _ent(text: str):  # type: ignore[no-untyped-def]
    got = extract(text)
    assert got is not None, f"extraction was uncertain for {text!r}"
    return got


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Convert 5 km to miles", "Convert 5 kilometers to miles"),
        ("How long is 5km?", "How long is 5 km?"),
        ("What is ten plus two?", "What is 10 + 2?"),
        ("What is the capital of France?", "Which city is the capital of France?"),
        ("What does the `os.getcwd()` call return?", "What does `os.getcwd()` return?"),
        ("Is 5 greater than 3?", "Is 5 more than 3?"),
        ("Read /etc/hosts please", "Please read /etc/hosts"),
        ("Why is the sky blue?", "What makes the sky blue?"),
        ("Why does it not work?", "Why doesn't it work?"),
        ("What is 1,000 plus 5?", "What is 1000 + 5?"),
        ("Explain TCP", "Describe TCP"),
        ("How many seconds are in a minute?", "How many seconds make up a minute?"),
        ("What is the difference between TCP and UDP?", "How does TCP differ from UDP?"),
        ("What does HTTP stand for?", "What is HTTP short for?"),
        ("What does HTTP stand for?", "What is the full form of HTTP?"),
        ("How do I disable logging?", "How do I turn logging off?"),
    ],
)
def test_entities_agree_on_true_paraphrases(a: str, b: str) -> None:
    assert mismatch(_ent(a), _ent(b)) is None


@pytest.mark.parametrize(
    ("a", "b", "reason"),
    [
        ("Convert 5 km to miles", "Convert 5 miles to km", "numbers"),
        ("How long is 5 km?", "How long is 50 km?", "numbers"),
        ("Is 5 greater than 3?", "Is 3 greater than 5?", "numbers"),
        ("Is 5 greater than 3?", "Is 5 less than 3?", "operators"),
        ("Convert miles to km", "Convert km to miles", "units"),
        ("What happened on January 5?", "What happened on February 5?", "dates"),
        ("Meeting on 2024-01-05", "Meeting on 2024-01-06", "dates"),
        ("What is the capital of France?", "What is the capital of Germany?", "proper"),
        ("How do I enable logging?", "How do I disable logging?", "actions"),
        ("How do I do this with sudo?", "How do I do this without sudo?", "negation"),
        ("Why is it working?", "Why is it not working?", "negation"),
        ("What does `get_user` return?", "What does `get_users` return?", "code"),
        ("Open /etc/hosts", "Open /etc/passwd", "paths"),
        ("What is error ORD-1234?", "What is error ORD-1235?", "identifiers"),
        ("Explain HTTP", "Explain HTTPS", "identifiers"),
        ("Is Alice taller than Bob?", "Is Bob taller than Alice?", "proper"),
        ("Is x == 3?", "Is x != 3?", "operators"),
        ("What is two plus three?", "What is two minus three?", "operators"),
        ("Which is larger, a mile or an inch?", "Which is smaller, a mile or an inch?", "actions"),
        ("Is a mammal a dog?", "Is a dog a mammal?", "word_order"),
        ("Is a square a rectangle?", "Is a rectangle a square?", "word_order"),
        ("Does cache A depend on cache B?", "Does cache B depend on cache A?", "word_order"),
    ],
)
def test_entities_reject_meaning_changes(a: str, b: str, reason: str) -> None:
    got = mismatch(_ent(a), _ent(b))
    assert got == f"entity_{reason}", (a, b, got)


@pytest.mark.parametrize(
    "text",
    [
        "What is x٣ plus 2?",  # Arabic-Indic digit
        "Explain `unclosed code",
        'Explain "unbalanced quote',
        "word " * 400,
        "Is 1e5 bigger than 2.3.4?",
        "今天 5 km",
        "café ​ 5",
    ],
)
def test_uncertain_extraction_returns_none(text: str) -> None:
    assert extract(text) is None


# --- semantic cache, with deterministic fakes for the models -----------------

import asyncio  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from app.cache.guard import check_semantic  # noqa: E402
from app.cache.keys import text_digest  # noqa: E402
from app.cache.layered import LayeredCache  # noqa: E402
from app.cache.nli import ExactTextFallbackScorer, NliScores  # noqa: E402
from app.cache.semantic import SemanticCache, SemanticPolicy  # noqa: E402

TASKS = {text_digest(SYSTEM): "qa"}
POLICY = SemanticPolicy(
    opted_in_tenants=frozenset({"tenantA", "tenantB"}), tasks=TASKS, timeout_s=0.5
)


def unit(*parts: float) -> np.ndarray:
    v = np.zeros(384, dtype=np.float32)
    v[: len(parts)] = parts
    return v / np.linalg.norm(v)


class FakeEmbedder:
    name = "fake-embedder"

    def __init__(self, vectors: dict[str, np.ndarray], delay: float = 0.0, fail: bool = False):
        self.vectors, self.delay, self.fail, self.calls = vectors, delay, fail, 0

    def embed(self, texts):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        return np.stack([self.vectors[t] for t in texts])


class FakeNli:
    kind = "nli_model"
    name = "fake-nli"

    def __init__(self, ab=(0.99, 0.0), ba=(0.99, 0.0), delay: float = 0.0, fail: bool = False):  # type: ignore[no-untyped-def]
        self.ab, self.ba, self.delay, self.fail = ab, ba, delay, fail
        self.pairs: list[tuple[str, str]] = []

    def score_pairs(self, pairs):  # type: ignore[no-untyped-def]
        self.pairs.extend(pairs)
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        out = []
        for i, _ in enumerate(pairs):
            ent, con = self.ab if i % 2 == 0 else self.ba
            out.append(NliScores(ent, con, 1.0 - ent - con))
        return out


A_Q, B_Q = "What is the capital of France?", "Which city is the capital of France?"
VECS = {
    A_Q: unit(1.0, 0.0),
    B_Q: unit(1.0, 0.1),  # cosine about 0.995
    "far": unit(0.0, 1.0),
    "What is the capital of Germany?": unit(1.0, 0.1),  # embeds close, entity differs
    "What is the capital of Spain?": unit(1.0, 0.1),
    "Why is the sky blue?": unit(1.0, 0.1),
}


def sem(nli: FakeNli | None = None, emb: FakeEmbedder | None = None, **policy: object):  # type: ignore[no-untyped-def]
    nli = nli or FakeNli()
    emb = emb or FakeEmbedder(VECS)
    pol = replace(POLICY, **policy) if policy else POLICY  # type: ignore[arg-type]
    return SemanticCache(CTX, emb, nli, pol), emb, nli


async def seeded(**kw):  # type: ignore[no-untyped-def]
    cache, emb, nli = sem(**kw)
    assert await cache.store_input(make_input(A_Q), "Paris.")
    emb.calls = 0
    nli.pairs.clear()
    return cache, emb, nli


async def test_semantic_hit_runs_both_nli_directions_and_fills_the_verdict() -> None:
    cache, _, nli = await seeded()
    got = await cache.lookup_input(make_input(B_Q))
    v = got.verdict
    assert v.hit and v.kind == "semantic" and got.text == "Paris."
    assert v.candidate_score is not None and v.candidate_score >= 0.9
    assert v.latency_ms is not None and v.provenance
    assert "fake-embedder" in v.provenance and "fake-nli" in v.provenance
    assert got.inference_ran
    assert nli.pairs == [(A_Q, B_Q), (B_Q, A_Q)], "both directions, premise first then swapped"


async def test_no_high_cosine_bypass_one_failing_direction_rejects() -> None:
    cache, _, nli = await seeded()
    cache._nli = FakeNli(ab=(0.99, 0.0), ba=(0.40, 0.0))  # type: ignore[attr-defined]
    cache._nli.name = nli.name  # type: ignore[attr-defined]
    got = await cache.lookup_input(make_input(A_Q.replace("What", "What")))  # cosine 1.0 query
    # identical text: the exact layer would hit, but the semantic layer alone must still
    # run NLI and reject on the weak direction
    assert not got.verdict.hit
    assert got.verdict.reason == "nli_not_entailed"
    assert got.verdict.candidate_score is not None and got.verdict.candidate_score > 0.99
    assert len(cache._nli.pairs) == 2  # type: ignore[attr-defined]


async def test_contradiction_above_ceiling_rejects() -> None:
    cache, _, _ = await seeded(nli=FakeNli(ab=(0.99, 0.0), ba=(0.90, 0.3)))
    got = await cache.lookup_input(make_input(B_Q))
    assert got.verdict.reason == "nli_contradiction"


async def test_nli_timeout_and_error_fail_closed() -> None:
    cache, _, _ = await seeded(nli=FakeNli(delay=0.4), timeout_s=0.05)
    slow = await cache.lookup_input(make_input(B_Q))
    assert not slow.verdict.hit and slow.verdict.reason == "nli_timeout"
    cache2, _, _ = await seeded(nli=FakeNli(fail=True))
    bad = await cache2.lookup_input(make_input(B_Q))
    assert not bad.verdict.hit and bad.verdict.reason == "nli_error"


async def test_embedder_timeout_and_error_fail_closed() -> None:
    cache, emb, _ = await seeded()
    emb.delay = 0.4
    cache.policy = replace(cache.policy, timeout_s=0.05)
    assert (await cache.lookup_input(make_input(B_Q))).verdict.reason == "embed_timeout"
    emb.delay, emb.fail = 0.0, True
    cache.policy = replace(cache.policy, timeout_s=0.5)
    assert (await cache.lookup_input(make_input(B_Q))).verdict.reason == "embed_error"


async def test_below_threshold_never_reaches_nli() -> None:
    cache, emb, nli = await seeded()
    emb.vectors["far"] = unit(0.0, 1.0)
    got = await cache.lookup_input(make_input("far"))
    assert got.verdict.reason == "below_threshold"
    assert got.verdict.candidate_score is not None and got.verdict.candidate_score < 0.9
    assert nli.pairs == []


async def test_entity_mismatch_above_threshold_is_rejected_before_nli() -> None:
    cache, _, nli = await seeded()
    got = await cache.lookup_input(make_input("What is the capital of Germany?"))
    assert not got.verdict.hit
    assert got.verdict.reason == "entity_proper"
    assert got.verdict.candidate_score and got.verdict.candidate_score > 0.9
    assert nli.pairs == []


async def test_uncertain_entity_extraction_rejects() -> None:
    cache, emb, nli = await seeded()
    odd = "Explain `unclosed code"
    emb.vectors[odd] = unit(1.0, 0.1)
    got = await cache.lookup_input(make_input(odd))
    assert got.verdict.reason == "entity_uncertain"
    assert nli.pairs == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"tenant_scope": "tenantC"}, "semantic_not_opted_in"),
        (
            {"messages": (("system", SYSTEM), ("user", "hi"), ("assistant", "yo"), ("user", B_Q))},
            "semantic_not_stateless",
        ),
        ({"messages": (("user", B_Q),)}, "semantic_not_stateless"),
        (
            {"messages": (("system", "You are a pirate."), ("user", B_Q))},
            "semantic_system_not_allowlisted",
        ),
        ({"messages": (("system", SYSTEM), ("user", B_Q * 30))}, "semantic_query_too_long"),
        ({"temperature": 0.3}, "bypass:creative_sampling"),
        ({"system_version": "sys-v2"}, "no_candidates"),
        ({"policy_version": "pol-2"}, "no_candidates"),
        ({"model_revision": "rev-2"}, "no_candidates"),
        ({"resolved_model": "x|y"}, "no_candidates"),
        ({"alias": "claude-haiku-5-5"}, "no_candidates"),
        ({"locale": "fr"}, "no_candidates"),
        ({"epoch": "9"}, "no_candidates"),
        ({"max_tokens": 5}, "no_candidates"),
        ({"response_format": '{"type":"json_object"}'}, "no_candidates"),
        ({"tenant_scope": "tenantB"}, "no_candidates"),
    ],
)
async def test_candidates_must_match_every_filter_before_search(
    change: dict[str, object], reason: str
) -> None:
    cache, emb, nli = await seeded()
    emb.vectors[B_Q * 30] = unit(1.0, 0.1)
    got = await cache.lookup_input(replace(make_input(B_Q), **change))  # type: ignore[arg-type]
    assert not got.verdict.hit
    assert got.verdict.reason == reason
    assert nli.pairs == [] and emb.calls == 0 or reason == "semantic_query_too_long"


async def test_a_changed_allowlisted_system_prompt_is_a_different_partition() -> None:
    other = "You are a concise factual assistant. Answer in one word."
    pol = replace(POLICY, tasks={**TASKS, text_digest(other): "qa"})
    cache = SemanticCache(CTX, FakeEmbedder(VECS), FakeNli(), pol)
    await cache.store_input(make_input(A_Q), "Paris.")
    moved = make_input(B_Q, messages=(("system", other), ("user", B_Q)))
    assert (await cache.lookup_input(moved)).verdict.reason == "no_candidates"


async def test_semantic_store_refuses_ineligible_and_unsafe_material() -> None:
    cache, _, _ = sem()
    assert not await cache.store_input(make_input(A_Q, tenant_scope="tenantC"), "x")
    assert not await cache.store_input(make_input(A_Q), "")
    assert not await cache.store_input(make_input(A_Q), "mail jane@example.com")
    assert not await cache.store_input(make_input(A_Q, temperature=0.5), "x")
    assert cache.size == 0


async def test_cached_semantic_entry_is_untrusted_on_read() -> None:
    cache, _, _ = await seeded()
    part = next(iter(cache._parts.values()))  # type: ignore[attr-defined]
    part.records[0].text = "Berlin."  # hash not updated
    assert (await cache.lookup_input(make_input(B_Q))).verdict.reason == "integrity_failed"
    cache2, _, _ = await seeded()
    next(iter(cache2._parts.values())).records[0].tenant = "tenantB"  # type: ignore[attr-defined]
    assert (await cache2.lookup_input(make_input(B_Q))).verdict.reason == "scope_mismatch"


async def test_semantic_ttl_kill_switch_deletion_and_staleness() -> None:
    clock = FakeClock()
    cache = SemanticCache(
        CTX, FakeEmbedder(VECS), FakeNli(), replace(POLICY, ttl_s=10), clock=clock
    )
    await cache.store_input(make_input(A_Q), "Paris.")
    clock.now += 11
    assert (await cache.lookup_input(make_input(B_Q))).verdict.reason == "expired"
    cache, _, _ = await seeded()
    cache.set_enabled(False)
    assert (await cache.lookup_input(make_input(B_Q))).verdict.reason == "kill_switch"
    assert not await cache.store_input(make_input(B_Q), "x")
    cache.set_enabled(True)
    assert cache.delete_tenant("tenantA") == 1 and cache.size == 0
    cache, _, _ = await seeded()
    assert cache.purge_stale(replace(CTX, policy_version="pol-9")) == 1 and cache.size == 0


async def test_semantic_capacity_is_bounded() -> None:
    cache, emb, _ = sem(max_per_partition=2)
    for i in range(4):
        q = f"What is the capital of country number {i}?"
        emb.vectors[q] = unit(1.0, 0.01 * i)
        await cache.store_input(make_input(q), "x")
    assert cache.size == 2


async def test_fallback_scorer_is_labelled_not_nli_and_rejects_all_but_identical_text() -> None:
    scorer = ExactTextFallbackScorer()
    assert scorer.kind == "NOT_NLI_exact_text_fallback" and "NOT" in scorer.name
    cache = SemanticCache(CTX, FakeEmbedder(VECS), scorer, POLICY)
    await cache.store_input(make_input(A_Q), "Paris.")
    para = await cache.lookup_input(make_input(B_Q))
    assert not para.verdict.hit and para.verdict.reason == "nli_not_entailed"
    cache2 = SemanticCache(
        CTX, FakeEmbedder({**VECS, "What is the capital of France": VECS[A_Q]}), scorer, POLICY
    )
    await cache2.store_input(make_input(A_Q), "Paris.")
    hit = await cache2.lookup_input(make_input("What is the capital of France"))
    assert hit.verdict.hit and "NOT_NLI_exact_text_fallback" in hit.verdict.reason


# --- layered ------------------------------------------------------------------


async def test_layered_exact_first_then_semantic_and_bypass_is_final() -> None:
    sc, emb, nli = sem()
    layered = LayeredCache(exact_cache(), sc)
    assert await layered.store_input(make_input(A_Q), "Paris.")
    emb.calls = 0
    exact = await layered.lookup_input(make_input(A_Q))
    assert exact.verdict.kind == "exact" and emb.calls == 0, "an exact hit never embeds"
    near = await layered.lookup_input(make_input(B_Q))
    assert near.verdict.kind == "semantic" and near.text == "Paris."
    bypass = await layered.lookup_input(make_input("What is the weather today?"))
    assert bypass.verdict.reason == "bypass:time_sensitive" and emb.calls == 1
    layered.set_enabled(False)
    assert (await layered.lookup_input(make_input(A_Q))).verdict.reason == "kill_switch"
    layered.set_enabled(True)
    assert layered.delete_tenant("tenantA") == 2
    assert not (await layered.lookup_input(make_input(A_Q))).verdict.hit


async def test_layered_protocol_surface_on_chat_requests() -> None:
    layered = LayeredCache(exact_cache(), None)
    req = ChatCompletionRequest.model_validate(
        {"model": "cognyx-auto", "messages": [{"role": "user", "content": "Define entropy."}]}
    )
    assert await layered.store(req, "tenantA", "Disorder.")
    assert (await layered.lookup(req, "tenantA")).hit
    assert not (await layered.lookup(req, "tenantB")).hit
    assert (await layered.lookup_served(req, "tenantA")).text == "Disorder."


def test_check_semantic_is_a_pure_function() -> None:
    gate = check_semantic(
        make_input(B_Q), opted_in=frozenset({"tenantA"}), tasks=TASKS, max_query_chars=400
    )
    assert gate.allowed and gate.task == "qa"
    assert asyncio.get_event_loop_policy() is not None


@pytest.mark.parametrize(
    "query",
    [
        "What is the capital of France? ",
        " What is the capital of France?",
        "What  is the capital of France?",
        "What is the capital\tof France?",
        "What is the capital of\nFrance?",
        "Explain:\nfor i in x:\n    print(i)",
        "Explain ```x = 1```",
    ],
)
def test_semantic_reuse_refuses_text_whose_whitespace_may_carry_meaning(query: str) -> None:
    gate = check_semantic(
        make_input(query), opted_in=frozenset({"tenantA"}), tasks=TASKS, max_query_chars=400
    )
    assert not gate.allowed
    assert gate.reason == "semantic_whitespace_sensitive"


# --- factory ----------------------------------------------------------------------


def test_factory_env_modes(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    from app.cache import NoOpCache
    from app.cache.factory import build_cache_from_env, cache_context
    from app.config import Settings

    settings = Settings()
    monkeypatch.delenv("COGNYX_CACHE", raising=False)
    assert isinstance(build_cache_from_env(settings, "r"), NoOpCache)
    monkeypatch.setenv("COGNYX_CACHE", "exact")
    assert isinstance(build_cache_from_env(settings, "r"), LayeredCache)
    monkeypatch.setenv("COGNYX_CACHE", "bogus")
    with pytest.raises(ValueError, match="COGNYX_CACHE"):
        build_cache_from_env(settings, "r")
    monkeypatch.setenv("COGNYX_CACHE", "semantic")
    with pytest.raises(RuntimeError, match="opt-in"):
        build_cache_from_env(settings, "r")
    monkeypatch.setenv("COGNYX_SEMANTIC_TENANTS", "t1")
    monkeypatch.setenv("COGNYX_SEMANTIC_TASKS", '{"qa": "fixed prompt"}')
    monkeypatch.setenv("COGNYX_MODEL_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="pinned ONNX models"):
        build_cache_from_env(settings, "r")
    ctx = cache_context(settings, "r")
    assert ctx.resolve("cognyx-auto") == f"{settings.small_model}|{settings.strong_model}"
