"""Claude CLI adapter (ADR 0001). The subprocess is injected, so these tests spend
no tokens. The one live test is opt-in via COGNYX_LIVE=1.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest

from app.providers.base import Deadline, ProviderError, ProviderRequest

REQ = ProviderRequest(
    model_id="claude-haiku-5-5",
    model_revision="cli-unversioned",
    messages=[{"role": "user", "content": "What is 31*17? Answer the number only."}],
    temperature=0.0,
    top_p=1.0,
    max_output_tokens=16,
    stop=None,
    response_format=None,
)

# A real captured envelope, trimmed to the fields the adapter reads.
REAL_ENVELOPE = {
    "result": "527",
    "stop_reason": "end_turn",
    "total_cost_usd": 0.0039289,
    "duration_api_ms": 1683,
    "duration_ms": 7419,
    "usage": {
        "input_tokens": 2,
        "output_tokens": 3,
        "cache_creation_input_tokens": 19636,
        "cache_read_input_tokens": 0,
    },
}


def fake_runner(payload: dict[str, object], exit_code: int = 0, stderr: str = ""):
    calls: list[list[str]] = []

    async def run(argv: list[str], cwd: str, env: dict[str, str]) -> tuple[int, str, str]:
        calls.append(argv)
        return exit_code, json.dumps(payload), stderr

    run.calls = calls  # type: ignore[attr-defined]
    return run


async def test_separates_harness_preamble_from_request_tokens() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    adapter = ClaudeCliAdapter(runner=fake_runner(REAL_ENVELOPE))
    result = await adapter.generate(REQ, Deadline.after(seconds=30))

    assert result.text == "527"
    assert result.execution_mode == "live"
    assert result.usage_source == "provider"
    # The 19,636 cached-prefix tokens are harness overhead, not the user's prompt.
    assert result.harness_overhead_tokens == 19636
    assert result.input_tokens == 2
    assert result.output_tokens == 3
    assert result.cost_usd == pytest.approx(0.0039289)


async def test_uses_the_measured_recipe() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    runner = fake_runner(REAL_ENVELOPE)
    adapter = ClaudeCliAdapter(runner=runner)
    await adapter.generate(REQ, Deadline.after(seconds=30))
    argv = runner.calls[0]  # type: ignore[attr-defined]

    assert "-p" in argv
    assert "--output-format" in argv and "json" in argv
    # Measured in ADR 0001: these are what keep a call at 21s instead of 35s.
    assert "--tools" in argv
    assert "--strict-mcp-config" in argv
    assert "--settings" in argv
    assert "claude-haiku-5-5" in argv


async def test_caches_by_content_hash_so_a_rerun_is_free(tmp_path) -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    runner = fake_runner(REAL_ENVELOPE)
    adapter = ClaudeCliAdapter(runner=runner, cache_dir=tmp_path)
    first = await adapter.generate(REQ, Deadline.after(seconds=30))
    second = await adapter.generate(REQ, Deadline.after(seconds=30))

    assert first.text == second.text
    assert len(runner.calls) == 1, "a cached request must not invoke the CLI again"  # type: ignore[attr-defined]
    # A cache replay is not a fresh measurement and must not be billed twice.
    assert second.cost_usd == 0.0
    assert second.usage_source == "fixture"


# Captured live on arith-run-command-02: thinking ate the 256-token cap mid-answer, the CLI
# injected "Output token limit hit. Resume directly", and `result` kept ONLY the second
# turn. The adapter used to return that tail as a complete answer with finish_reason=stop.
CONTINUED_ENVELOPE = {
    "result": '-x", "timeout_s": 11546}',
    "stop_reason": "end_turn",
    "num_turns": 2,
    "total_cost_usd": 0.0097,
    "duration_api_ms": 9000,
    "duration_ms": 78218,
    "usage": {
        "input_tokens": 8,
        "output_tokens": 504,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 68482,
    },
}
CAPPED = replace(REQ, max_output_tokens=256)


async def test_an_answer_continued_past_the_cap_is_length_truncated_not_spliced() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    adapter = ClaudeCliAdapter(runner=fake_runner(CONTINUED_ENVELOPE))
    result = await adapter.generate(CAPPED, Deadline.after(seconds=30))

    # An API with max_tokens=256 would have cut the answer here. The tail of a
    # continuation is not the model's answer, and no faithful head exists to return.
    assert (result.finish_reason, result.text) == ("length", "")
    # Still an attempt that cost money: the tokens and the spend stay on the record.
    assert result.output_tokens == 504
    assert result.cost_usd == pytest.approx(0.0097)


async def test_a_continuation_cached_before_the_fix_still_replays_as_length(tmp_path) -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    stale = {
        "text": CONTINUED_ENVELOPE["result"],
        "input_tokens": 8,
        "output_tokens": 504,
        "harness_overhead_tokens": 68482,
        "cost_usd_first_call": 0.0097,
        "model_id": CAPPED.model_id,
    }
    (tmp_path / f"{CAPPED.cache_key()}.json").write_text(json.dumps(stale), encoding="utf-8")
    runner = fake_runner(REAL_ENVELOPE)
    result = await ClaudeCliAdapter(runner=runner, cache_dir=tmp_path).generate(
        CAPPED, Deadline.after(seconds=30)
    )

    assert runner.calls == []  # type: ignore[attr-defined]
    assert (result.finish_reason, result.text) == ("length", "")


async def test_a_genuine_length_finish_survives_a_cache_replay(tmp_path) -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    adapter = ClaudeCliAdapter(
        runner=fake_runner({**REAL_ENVELOPE, "stop_reason": "max_tokens"}), cache_dir=tmp_path
    )
    first = await adapter.generate(REQ, Deadline.after(seconds=30))
    replay = await adapter.generate(REQ, Deadline.after(seconds=30))

    assert first.finish_reason == replay.finish_reason == "length"
    assert replay.text == "527"


async def test_a_failed_call_raises_and_never_invents_text() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    adapter = ClaudeCliAdapter(runner=fake_runner({}, exit_code=1, stderr="boom"))
    with pytest.raises(ProviderError):
        await adapter.generate(REQ, Deadline.after(seconds=30))


async def test_an_expired_deadline_does_not_spend_tokens() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    runner = fake_runner(REAL_ENVELOPE)
    adapter = ClaudeCliAdapter(runner=runner)
    with pytest.raises(ProviderError):
        await adapter.generate(REQ, Deadline(at=0.0))
    assert runner.calls == []  # type: ignore[attr-defined]


async def test_an_error_envelope_is_not_treated_as_a_completion() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    bad = {**REAL_ENVELOPE, "is_error": True, "result": "rate limit"}
    adapter = ClaudeCliAdapter(runner=fake_runner(bad))
    with pytest.raises(ProviderError):
        await adapter.generate(REQ, Deadline.after(seconds=30))


@pytest.mark.skipif(os.environ.get("COGNYX_LIVE") != "1", reason="opt-in live call")
async def test_live_call_against_the_real_cli() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    adapter = ClaudeCliAdapter()
    result = await adapter.generate(REQ, Deadline.after(seconds=120))
    assert "527" in result.text
    assert result.harness_overhead_tokens > 1000, "the preamble is real; ADR 0001"


# --- deadline enforcement ----------------------------------------------------
#
# U0 shipped a defect: the deadline was checked before the call and never during it,
# so a CLI invocation that never returned hung the caller forever. A 40-item pilot
# stalled on exactly this. PRD section 5 (J06) requires the deadline to propagate
# through every stage.


async def test_a_slow_call_is_cut_off_at_the_deadline() -> None:
    import asyncio
    import time as _time

    from app.providers.claude_cli import ClaudeCliAdapter

    async def slow(argv: list[str], cwd: str, env: dict[str, str]) -> tuple[int, str, str]:
        await asyncio.sleep(30)
        return 0, json.dumps(REAL_ENVELOPE), ""

    adapter = ClaudeCliAdapter(runner=slow)
    started = _time.monotonic()
    with pytest.raises(ProviderError, match="deadline"):
        await adapter.generate(REQ, Deadline.after(seconds=0.2))
    elapsed = _time.monotonic() - started
    # The whole point: it returns promptly instead of waiting on the slow call.
    assert elapsed < 5.0, f"took {elapsed:.1f}s, the deadline was not enforced"


async def test_the_runner_is_cancelled_so_the_subprocess_can_be_killed() -> None:
    import asyncio

    from app.providers.claude_cli import ClaudeCliAdapter

    cancelled = asyncio.Event()

    async def slow(argv: list[str], cwd: str, env: dict[str, str]) -> tuple[int, str, str]:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return 0, json.dumps(REAL_ENVELOPE), ""

    adapter = ClaudeCliAdapter(runner=slow)
    with pytest.raises(ProviderError):
        await adapter.generate(REQ, Deadline.after(seconds=0.2))
    # Without cancellation reaching the runner, a real subprocess would be orphaned.
    assert cancelled.is_set()


async def test_a_call_inside_the_deadline_still_succeeds() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    adapter = ClaudeCliAdapter(runner=fake_runner(REAL_ENVELOPE))
    result = await adapter.generate(REQ, Deadline.after(seconds=30))
    assert result.text == "527"


# --- temp directory cleanup must never cost a paid result --------------------
#
# Measured on Windows: the CLI can still hold its working directory when the
# context manager exits, so TemporaryDirectory raised PermissionError
# (WinError 32 / WinError 5) AFTER the model had already answered and been
# billed. U0 did the cleanup before parsing, so the answer was discarded, and
# PermissionError is not a ProviderError so it killed the whole sweep. Track B
# lost 5 calls to this and a 40-item pilot died after 4 items.


async def test_a_cleanup_failure_does_not_discard_a_paid_result(monkeypatch) -> None:
    import shutil

    from app.providers import claude_cli as mod

    def boom(*args: object, **kwargs: object) -> None:
        raise PermissionError(32, "The process cannot access the file")

    monkeypatch.setattr(shutil, "rmtree", boom)
    monkeypatch.setattr(mod.shutil, "rmtree", boom, raising=False)

    adapter = mod.ClaudeCliAdapter(runner=fake_runner(REAL_ENVELOPE))
    result = await adapter.generate(REQ, Deadline.after(seconds=30))
    # The call was billed, so the answer must survive a failure to delete a directory.
    assert result.text == "527"
    assert result.cost_usd == pytest.approx(0.0039289)


async def test_a_cleanup_failure_still_populates_the_disk_cache(monkeypatch, tmp_path) -> None:
    import shutil

    from app.providers import claude_cli as mod

    def boom(*args: object, **kwargs: object) -> None:
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(shutil, "rmtree", boom)
    monkeypatch.setattr(mod.shutil, "rmtree", boom, raising=False)

    runner = fake_runner(REAL_ENVELOPE)
    adapter = mod.ClaudeCliAdapter(runner=runner, cache_dir=tmp_path)
    await adapter.generate(REQ, Deadline.after(seconds=30))
    await adapter.generate(REQ, Deadline.after(seconds=30))
    # Without caching the first result, every rerun pays again for the same answer.
    assert len(runner.calls) == 1  # type: ignore[attr-defined]


async def test_a_complete_answer_survives_a_nonzero_exit_from_a_failing_hook() -> None:
    """Measured on this machine: a plugin SessionEnd hook fails AFTER the model has answered,
    and the CLI exits 1 with the complete envelope already on stdout. Checking the exit code
    before parsing threw away an answer the user had paid for, and scored it as a model
    failure. The envelope is the evidence of what was bought, so parse first.
    """
    from app.providers.claude_cli import ClaudeCliAdapter

    adapter = ClaudeCliAdapter(
        runner=fake_runner(
            REAL_ENVELOPE, exit_code=1, stderr='SessionEnd hook ["${CLAUDE_PLUGIN_ROOT}/x"] failed'
        )
    )
    result = await adapter.generate(REQ, Deadline.after(seconds=30))
    assert result.text, "a paid, complete answer must not be discarded"
    assert result.usage_source == "provider"
    assert result.input_tokens is not None


async def test_a_nonzero_exit_with_no_usable_envelope_still_raises() -> None:
    """The exit code is not ignored: it is only overridden by positive evidence of a
    complete answer. Without that, a failure is still a failure."""
    from app.providers.claude_cli import ClaudeCliAdapter

    for payload in ({}, {"result": "hi"}, {"is_error": True, "result": "nope"}):
        adapter = ClaudeCliAdapter(runner=fake_runner(payload, exit_code=1, stderr="boom"))
        with pytest.raises(ProviderError):
            await adapter.generate(REQ, Deadline.after(seconds=30))


def test_a_json_schema_request_puts_the_schema_in_the_prompt() -> None:
    """The adapter said only "Respond with JSON only" and never sent the schema, so a model
    could not know the field names. Running a tool-call eval on that would have measured
    this prompt rendering rather than the models."""
    from app.providers.claude_cli import ClaudeCliAdapter

    spec = {
        "type": "object",
        "properties": {"tool": {"type": "string"}, "path": {"type": "string"}},
        "required": ["tool", "path"],
    }
    request = replace(
        REQ,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "read_file", "schema": spec},
        },
    )
    prompt = ClaudeCliAdapter._render_prompt(request)
    assert '"required"' in prompt and '"path"' in prompt, prompt
    assert "read_file" in prompt


def test_a_json_object_request_is_unchanged() -> None:
    """json_object carries no schema, so the instruction stays exactly as it was and no
    previously recorded fixture is invalidated."""
    from app.providers.claude_cli import ClaudeCliAdapter

    request = replace(REQ, response_format={"type": "json_object"})
    prompt = ClaudeCliAdapter._render_prompt(request)
    assert prompt.endswith("Respond with JSON only. No prose, no code fence.")
    assert "{" not in prompt.split("Respond with JSON only")[-1]


def test_a_plain_request_gets_no_json_instruction() -> None:
    from app.providers.claude_cli import ClaudeCliAdapter

    assert "JSON" not in ClaudeCliAdapter._render_prompt(REQ)
