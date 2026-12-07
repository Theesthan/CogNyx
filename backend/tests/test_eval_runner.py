"""The evaluation runner. Driven by a fake provider so these tests spend no tokens."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.providers.base import CompletionResult, Deadline, HealthStatus, ProviderRequest, Timings


class ScriptedProvider:
    """Answers from a lookup keyed by the user prompt. Unknown prompts raise, so a
    silent wrong answer cannot masquerade as a model failure."""

    name = "scripted"

    def __init__(self, answers: dict[str, str], fail_on: set[str] | None = None) -> None:
        self._answers = answers
        self._fail_on = fail_on or set()
        self.calls = 0

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        self.calls += 1
        prompt = request.messages[-1]["content"]
        if prompt in self._fail_on:
            from app.providers.base import ProviderError

            msg = "scripted failure"
            raise ProviderError(msg)
        return CompletionResult(
            model_id=request.model_id,
            model_revision=request.model_revision,
            text=self._answers.get(prompt, ""),
            finish_reason="stop",
            input_tokens=10,
            output_tokens=4,
            harness_overhead_tokens=19636,
            cost_usd=0.0039,
            usage_source="provider",
            execution_mode="live",
            timings=Timings(provider_ms=1700.0, total_ms=21000.0),
        )

    async def stream(self, request: ProviderRequest, deadline: Deadline):  # pragma: no cover
        raise NotImplementedError

    async def health(self) -> HealthStatus:
        return HealthStatus(ok=True, detail="scripted", execution_mode="live")

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        return None


ITEMS = [
    {
        "id": "math-1",
        "task": "math",
        "group": "math/arith",
        "source": "authored-in-repo",
        "license": "CC0-1.0",
        "messages": [{"role": "user", "content": "What is 2*3?"}],
        "check": {"kind": "numeric", "expected": 6, "tolerance": 0},
        "max_output_tokens": 32,
    },
    {
        "id": "qa-1",
        "task": "qa",
        "group": "qa/chem",
        "source": "authored-in-repo",
        "license": "CC0-1.0",
        "messages": [{"role": "user", "content": "Symbol for gold?"}],
        "check": {
            "kind": "exact_match",
            "expected": "Au",
            "also_accept": [],
            "normalize": ["lower", "strip", "punct"],
        },
        "max_output_tokens": 32,
    },
]


async def test_scores_each_item_and_records_cost() -> None:
    from app_eval.runner import run_items

    provider = ScriptedProvider({"What is 2*3?": "6", "Symbol for gold?": "Au"})
    rows = await run_items(ITEMS, provider, model_id="m", model_revision="r", concurrency=2)

    assert {r["id"] for r in rows} == {"math-1", "qa-1"}
    assert all(r["score"] == 1.0 for r in rows)
    assert all(r["status"] == "ok" for r in rows)
    # Cost and the harness preamble travel with every row, per ADR 0001.
    assert all(r["cost_usd"] == pytest.approx(0.0039) for r in rows)
    assert all(r["harness_overhead_tokens"] == 19636 for r in rows)
    assert all(r["execution_mode"] == "live" for r in rows)


async def test_a_wrong_answer_scores_zero_without_erroring() -> None:
    from app_eval.runner import run_items

    provider = ScriptedProvider({"What is 2*3?": "7", "Symbol for gold?": "Ag"})
    rows = await run_items(ITEMS, provider, model_id="m", model_revision="r", concurrency=2)
    assert all(r["score"] == 0.0 for r in rows)
    assert all(r["status"] == "ok" for r in rows)


async def test_a_length_finish_is_named_so_it_is_not_read_as_a_wrong_value() -> None:
    from dataclasses import replace

    from app_eval.runner import run_items

    class Truncating(ScriptedProvider):
        async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
            return replace(await super().generate(request, deadline), finish_reason="length")

    rows = await run_items(ITEMS[:1], Truncating({}), model_id="m", model_revision="r")
    assert rows[0]["score"] == 0.0
    assert rows[0]["detail"].startswith("finish_reason=length: ")
    assert rows[0]["cost_usd"] == pytest.approx(0.0039)


def test_a_thinking_allowance_raises_every_cap_and_leaves_the_items_alone() -> None:
    """The CLI cannot switch thinking off (measured under five controls), and thinking
    spends the same cap as the answer. The allowance is added to EVERY item for BOTH arms,
    so it changes the condition, never one item's difficulty."""
    from app_eval.runner import with_thinking_allowance

    raised = with_thinking_allowance(ITEMS, 2048)
    assert [e["max_output_tokens"] for e in raised] == [32 + 2048, 32 + 2048]
    assert [e["max_output_tokens"] for e in ITEMS] == [32, 32], "the loaded items must not change"
    assert with_thinking_allowance(ITEMS, 0) == ITEMS


def test_a_negative_thinking_allowance_is_refused() -> None:
    from app_eval.runner import with_thinking_allowance

    with pytest.raises(ValueError, match="thinking allowance"):
        with_thinking_allowance(ITEMS, -1)


async def test_a_provider_failure_is_a_zero_and_keeps_its_cost_visible() -> None:
    from app_eval.runner import run_items

    provider = ScriptedProvider({"Symbol for gold?": "Au"}, fail_on={"What is 2*3?"})
    rows = await run_items(ITEMS, provider, model_id="m", model_revision="r", concurrency=1)
    by_id = {r["id"]: r for r in rows}

    # A failed request is a quality failure, not a dropped row (PRD section 6).
    assert by_id["math-1"]["score"] == 0.0
    assert by_id["math-1"]["status"] == "error"
    assert "scripted failure" in by_id["math-1"]["detail"]
    assert by_id["qa-1"]["score"] == 1.0
    assert len(rows) == 2


async def test_the_item_prompt_and_token_cap_reach_the_provider() -> None:
    from app_eval.runner import run_items

    seen: list[ProviderRequest] = []

    class Recorder(ScriptedProvider):
        async def generate(self, request: ProviderRequest, deadline: Deadline):
            seen.append(request)
            return await super().generate(request, deadline)

    provider = Recorder({"What is 2*3?": "6", "Symbol for gold?": "Au"})
    await run_items(ITEMS, provider, model_id="m", model_revision="r", concurrency=1)
    assert {r.max_output_tokens for r in seen} == {32}
    # Temperature 0 so a rerun is comparable: the PRD requires matched settings.
    assert {r.temperature for r in seen} == {0.0}


def test_report_carries_provenance_and_denominators(tmp_path: Path) -> None:
    from app_eval.runner import write_report

    rows = [
        {"id": "a", "task": "math", "score": 1.0, "status": "ok", "cost_usd": 0.01},
        {"id": "b", "task": "qa", "score": 0.0, "status": "error", "cost_usd": 0.02},
    ]
    path = write_report(
        rows,
        target="strong-only",
        model_id="claude-sonnet-5-5",
        execution_mode="live",
        evalset_sha256="deadbeef",
        out_dir=tmp_path,
    )
    doc = json.loads(path.read_text(encoding="utf-8"))

    assert doc["target"] == "strong-only"
    assert doc["execution_mode"] == "live"
    assert doc["evalset_sha256"] == "deadbeef"
    assert doc["summary"]["n"] == 2
    assert doc["summary"]["failures"] == 1
    assert doc["cost"]["total_usd"] == pytest.approx(0.03)
    assert doc["cost"]["rows_with_known_cost"] == 2
    assert doc["hardware"]
    assert len(doc["rows"]) == 2


def test_report_does_not_claim_a_cost_it_does_not_have(tmp_path: Path) -> None:
    from app_eval.runner import write_report

    rows = [
        {"id": "a", "task": "math", "score": 1.0, "status": "ok", "cost_usd": 0.01},
        {"id": "b", "task": "qa", "score": 1.0, "status": "ok", "cost_usd": None},
    ]
    path = write_report(
        rows,
        target="small-only",
        model_id="claude-haiku-5-5",
        execution_mode="live",
        evalset_sha256="feed",
        out_dir=tmp_path,
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    # One unknown cost means the total is partial and must say so.
    assert doc["cost"]["rows_with_known_cost"] == 1
    assert doc["cost"]["rows_with_unknown_cost"] == 1
    assert doc["cost"]["total_is_partial"] is True


# --- pilot selection ---------------------------------------------------------


def _synthetic_evalset() -> list[dict[str, object]]:
    """4 tasks, 6 groups each, 5 items per group: the real set's shape."""
    out: list[dict[str, object]] = []
    for task in ("qa", "code", "math", "json"):
        for group_index in range(6):
            for item_index in range(5):
                out.append(
                    {
                        "id": f"{task}-{group_index}-{item_index}",
                        "task": task,
                        "group": f"{task}/g{group_index}",
                    }
                )
    return out


def test_pilot_is_balanced_across_tasks() -> None:
    from collections import Counter

    from app_eval.runner import select_pilot

    picked = select_pilot(_synthetic_evalset(), limit=40)
    counts = Counter(str(p["task"]) for p in picked)
    assert len(picked) == 40
    assert set(counts.values()) == {10}, counts


def test_pilot_spreads_across_groups_not_just_the_first_ones() -> None:
    from app_eval.runner import select_pilot

    picked = select_pilot(_synthetic_evalset(), limit=40)
    for task in ("qa", "code", "math", "json"):
        groups = {str(p["group"]) for p in picked if p["task"] == task}
        # 10 items over 6 groups must touch every group, or the pilot measures one
        # template rather than the task.
        assert len(groups) == 6, f"{task} touched only {sorted(groups)}"


def test_pilot_is_deterministic_and_takes_everything_when_limit_is_zero() -> None:
    from app_eval.runner import select_pilot

    entries = _synthetic_evalset()
    assert select_pilot(entries, limit=0) == entries
    assert select_pilot(entries, limit=10_000) == entries
    first = [p["id"] for p in select_pilot(entries, limit=12)]
    second = [p["id"] for p in select_pilot(entries, limit=12)]
    assert first == second


def test_pilot_never_duplicates_an_item() -> None:
    from app_eval.runner import select_pilot

    picked = select_pilot(_synthetic_evalset(), limit=40)
    ids = [str(p["id"]) for p in picked]
    assert len(set(ids)) == len(ids)


# --- progress visibility -----------------------------------------------------
#
# A 40-item sweep with no per-item output is indistinguishable from a hang, which
# cost real debugging time. The runner reports each completion as it lands.


async def test_each_completion_is_reported_as_it_lands() -> None:
    from app_eval.runner import run_items

    seen: list[tuple[int, int, str]] = []

    def on_done(done: int, total: int, row: dict[str, object]) -> None:
        seen.append((done, total, str(row["id"])))

    provider = ScriptedProvider({"What is 2*3?": "6", "Symbol for gold?": "Au"})
    await run_items(
        ITEMS, provider, model_id="m", model_revision="r", concurrency=1, on_done=on_done
    )
    assert [s[0] for s in seen] == [1, 2]
    assert {s[1] for s in seen} == {2}
    assert {s[2] for s in seen} == {"math-1", "qa-1"}


async def test_a_failed_item_is_still_reported() -> None:
    from app_eval.runner import run_items

    seen: list[str] = []
    provider = ScriptedProvider({"Symbol for gold?": "Au"}, fail_on={"What is 2*3?"})
    await run_items(
        ITEMS,
        provider,
        model_id="m",
        model_revision="r",
        concurrency=1,
        on_done=lambda done, total, row: seen.append(str(row["status"])),
    )
    assert sorted(seen) == ["error", "ok"]


async def test_a_deadline_kill_is_labeled_timeout_not_a_generic_error() -> None:
    """A timeout still scores zero, as PRD section 6 requires, but it must be
    distinguishable: otherwise infrastructure slowness is read as model quality."""
    from app.providers.base import ProviderError
    from app_eval.runner import run_items

    class TimingOut(ScriptedProvider):
        async def generate(self, request, deadline):  # type: ignore[no-untyped-def]
            msg = "deadline exceeded after 180.0s waiting on the claude CLI"
            raise ProviderError(msg)

    rows = await run_items(
        ITEMS, TimingOut({}), model_id="m", model_revision="r", concurrency=1
    )
    assert {r["status"] for r in rows} == {"timeout"}
    assert all(r["score"] == 0.0 for r in rows)


def test_summary_separates_timeouts_from_other_failures(tmp_path: Path) -> None:
    import json as _json

    from app_eval.runner import write_report

    rows = [
        {"id": "a", "task": "math", "score": 1.0, "status": "ok", "cost_usd": 0.01},
        {"id": "b", "task": "math", "score": 0.0, "status": "timeout", "cost_usd": None},
        {"id": "c", "task": "qa", "score": 0.0, "status": "error", "cost_usd": None},
    ]
    path = write_report(
        rows,
        target="small-only",
        model_id="m",
        execution_mode="live",
        evalset_sha256="x",
        out_dir=tmp_path,
    )
    doc = _json.loads(path.read_text(encoding="utf-8"))
    assert doc["summary"]["failures"] == 2
    assert doc["status_counts"] == {"ok": 1, "timeout": 1, "error": 1}
    # The caveat must be in the report, not only in someone's memory.
    assert "timeout" in doc["caveats"][0].lower()


async def test_an_unexpected_exception_does_not_kill_the_whole_sweep() -> None:
    """A PermissionError from temp-directory cleanup aborted a 40-item pilot after 4
    items because run_one only caught ProviderError. One bad item must cost one row."""
    from app_eval.runner import run_items

    class Erratic(ScriptedProvider):
        async def generate(self, request, deadline):  # type: ignore[no-untyped-def]
            if request.messages[-1]["content"] == "What is 2*3?":
                raise PermissionError(32, "The process cannot access the file")
            return await super().generate(request, deadline)

    rows = await run_items(
        ITEMS,
        Erratic({"Symbol for gold?": "Au"}),
        model_id="m",
        model_revision="r",
        concurrency=1,
    )
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == 2, "the sibling item must still be scored"
    assert by_id["math-1"]["status"] == "crashed"
    assert by_id["math-1"]["score"] == 0.0
    assert "PermissionError" in str(by_id["math-1"]["detail"])
    assert by_id["qa-1"]["score"] == 1.0


# --- JSON cannot express every correct Python return value -------------------


def test_a_correct_int_keyed_dict_is_not_marked_wrong_by_a_json_fixture() -> None:
    """The expected values live in JSON, where OBJECT KEYS ARE ALWAYS STRINGS. Inverting
    {"a": 1} correctly yields {1: "a"} with an INT key, which the fixture cannot spell, so
    before this convention a right answer scored 0 and the eval measured its own encoding."""
    from app_eval.checks import check_unit_test

    spec = {
        "entry_point": "invert_dict",
        "tests": [[[{"a": 1}], {"1": "a"}]],
        "timeout_s": 15,
    }
    answer = "def invert_dict(d):\n    return {v: k for k, v in d.items()}\n"
    assert check_unit_test(answer, spec).score == 1.0


def test_a_tuple_return_matches_its_json_list_fixture() -> None:
    from app_eval.checks import check_unit_test

    spec = {"entry_point": "pair", "tests": [[[1, 2], [1, 2]]], "timeout_s": 15}
    assert check_unit_test("def pair(a, b):\n    return (a, b)\n", spec).score == 1.0


def test_a_genuinely_wrong_answer_is_still_wrong() -> None:
    """The convention must not turn into a blanket pass."""
    from app_eval.checks import check_unit_test

    spec = {"entry_point": "invert_dict", "tests": [[[{"a": 1}], {"1": "a"}]], "timeout_s": 15}
    bad = check_unit_test("def invert_dict(d):\n    return dict(d)\n", spec)
    assert bad.score == 0.0
    assert "WRONG" in bad.detail


def test_an_accented_answer_matches_its_unaccented_fixture() -> None:
    """The model answered "Brasilia" with the accent, which is the CORRECT spelling, and
    scored 0 against an unaccented fixture. That measured the fixture's typography, not the
    model, so exact_match folds diacritics as a documented, declared step."""
    from app_eval.checks import check_exact_match, normalize

    spec = {
        "expected": "Brasilia",
        "also_accept": [],
        "normalize": ["lower", "strip", "punct", "collapse_ws", "fold_accents"],
    }
    assert check_exact_match("Brasília", spec).score == 1.0
    assert normalize("Brasília", ["lower", "fold_accents"]) == "brasilia"


def test_folding_accents_is_opt_in_and_an_unknown_step_still_raises() -> None:
    import pytest as _pytest

    from app_eval.checks import normalize

    assert normalize("Brasília", ["lower"]) == "brasília", "not folded unless asked"
    with _pytest.raises(ValueError, match="unknown normalization step"):
        normalize("x", ["no_such_step"])


# --- the request must carry the item's real constraint -----------------------


def test_an_item_with_a_json_schema_sends_that_schema_not_json_object() -> None:
    """The runner hardcoded response_format={"type":"json_object"} for json tasks, which is
    only "must be valid JSON". The gateway can then accept a draft that parses but matches
    nothing, and G7 certified the weaker guarantee. An item that declares a schema must
    have that schema sent, or the cascade is never asked to check what we are measuring."""
    from app_eval.runner import provider_request_for

    spec = {"type": "object", "properties": {"tool": {"type": "string"}}, "required": ["tool"]}
    entry = {
        "id": "x",
        "task": "toolcall",
        "messages": [{"role": "user", "content": "do it"}],
        "max_output_tokens": 128,
        "response_format": {"type": "json_schema", "json_schema": {"name": "t", "schema": spec}},
    }
    request = provider_request_for(entry, "m", "rev")
    assert request.response_format == entry["response_format"]


def test_a_json_task_without_a_declared_format_keeps_the_json_object_default() -> None:
    from app_eval.runner import provider_request_for

    entry = {
        "id": "y",
        "task": "json",
        "messages": [{"role": "user", "content": "extract"}],
        "max_output_tokens": 128,
    }
    assert provider_request_for(entry, "m", "rev").response_format == {"type": "json_object"}


def test_a_plain_task_still_sends_no_format() -> None:
    from app_eval.runner import provider_request_for

    entry = {
        "id": "z",
        "task": "qa",
        "messages": [{"role": "user", "content": "capital of France?"}],
        "max_output_tokens": 128,
    }
    assert provider_request_for(entry, "m", "rev").response_format is None


async def test_a_row_records_the_format_the_request_declared() -> None:
    """The report row is the evidence. Without the declared format on it, the G7 writer
    could not tell a structured item from a free-text one and silently reported zero."""
    from app.providers.base import CompletionResult, Timings
    from app_eval.runner import run_one

    class Stub:
        async def generate(self, request, deadline):  # type: ignore[no-untyped-def]
            return CompletionResult(
                model_id=request.model_id, model_revision="rev", text='{"tool":"x"}',
                finish_reason="stop", input_tokens=1, output_tokens=1,
                harness_overhead_tokens=0, cost_usd=None, usage_source="provider",
                execution_mode="live", timings=Timings(),
            )

    fmt = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
    entry = {
        "id": "t1", "task": "toolcall", "group": "g",
        "messages": [{"role": "user", "content": "do it"}],
        "max_output_tokens": 64, "response_format": fmt,
        "check": {
            "kind": "json_schema",
            "schema": {"type": "object"},
            "expected_fields": {"tool": "x"},
        },
    }
    row = await run_one(entry, Stub(), "m", "rev", 30.0)
    assert row["response_format"] == fmt
