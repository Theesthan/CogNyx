"""Claude Code CLI as a model provider (ADR 0001).

The CLI is the maintainer's zero-key path to a real small/strong pair, because the build
machine cannot host weights. What it costs is measured, not assumed:

- ~19.6k input tokens of harness preamble per call, reported here as
  `harness_overhead_tokens` and never folded into the user's prompt tokens.
- `cache_read_input_tokens` is 0 on every call: the preamble is not byte-stable across
  processes, so the 1h ephemeral cache can never be reused. Every call pays it again.
- ~21s of process boot against ~1.7s of API time, which is why a disk cache keyed by a
  content hash exists: a rerun of the same request costs nothing and takes milliseconds.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

from app.providers.base import (
    CompletionResult,
    Deadline,
    HealthStatus,
    ProviderError,
    ProviderRequest,
    StreamEvent,
    Timings,
)
from app.schemas import FinishReason

Runner = Callable[[list[str], str, dict[str, str]], Awaitable[tuple[int, str, str]]]

# Measured in ADR 0001. --tools "" drops the built-in tool definitions, --strict-mcp-config
# skips MCP servers, and an empty hooks object stops plugin hooks, which together cut boot
# from ~35s to ~21s. MAX_THINKING_TOKENS=0 was meant to stop the models spending their output
# budget thinking. Measured 2026-12-06 with a stream-json probe: it does NOT. Both haiku and
# sonnet still emit thinking blocks, and the thinking counts against the output cap.
log = logging.getLogger("cognyx.provider.claude_cli")

_JSON_ONLY = "Respond with JSON only. No prose, no code fence."


def _honest_finish(
    request: ProviderRequest, text: str, output_tokens: int, finish: FinishReason
) -> tuple[str, FinishReason]:
    """What an API with this output cap would have returned.

    One API turn can never exceed the cap, so more output tokens than the cap means the CLI
    hit it and ran another turn ("Output token limit hit. Resume directly"), and `result`
    holds only that LAST turn: measured returning '315}' for a complete invoice answer, and
    clean JSON where the cut fell before it. Either is a splice, not the model's answer
    under this cap. The truncated head is not in the envelope, so there is no faithful text
    to return: empty text and finish_reason=length, which the cascade already rejects.
    """
    cap = request.max_output_tokens
    if cap is not None and output_tokens > cap:
        log.warning(
            "claude CLI spent %d output tokens against a cap of %d and continued past it; "
            "returning finish_reason=length instead of the spliced final turn",
            output_tokens,
            cap,
        )
        return "", "length"
    return text, finish


def _format_instruction(fmt: dict[str, object]) -> str:
    """What the model is told about the response format.

    A json_schema request MUST carry its schema: without it the model cannot know the field
    names, and an eval run that way would measure this rendering rather than the model.
    json_object carries no schema, so its instruction is unchanged and no recorded fixture
    is invalidated.
    """
    raw = fmt.get("json_schema") if fmt.get("type") == "json_schema" else None
    if not isinstance(raw, dict):
        return _JSON_ONLY
    inner = raw.get("schema")
    spec = inner if isinstance(inner, dict) else raw
    name = raw.get("name")
    named = f" The object is the arguments for {name}." if isinstance(name, str) else ""
    return (
        f"{_JSON_ONLY} It must validate against this JSON Schema.{named}\n"
        f"{json.dumps(spec, sort_keys=True)}"
    )


BASE_FLAGS = (
    "-p",
    "--tools",
    "",
    "--strict-mcp-config",
    "--settings",
    '{"hooks":{}}',
    "--output-format",
    "json",
)

SYSTEM_PROMPT = (
    "You are a model being evaluated through an API gateway. Answer the user's request "
    "directly and completely. No preamble, no commentary, no questions back."
)


async def _subprocess_runner(
    argv: list[str], cwd: str, env: dict[str, str]
) -> tuple[int, str, str]:
    """Run the CLI. stdout is captured separately because stderr carries hook noise
    that would corrupt a merged JSON stream (measured).

    On cancellation, which is how a deadline arrives here, the child is killed before
    this returns. Without that the process is orphaned and keeps a CPU core and a few
    hundred MB for as long as it feels like it.
    """
    proc = await asyncio.create_subprocess_exec(  # noqa: S603
        *argv,
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await proc.communicate()
    except asyncio.CancelledError:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            await proc.wait()
        raise
    return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


class ClaudeCliAdapter:
    name = "claude_cli"

    def __init__(
        self,
        runner: Runner | None = None,
        cache_dir: Path | None = None,
        executable: str = "claude",
    ) -> None:
        self._runner: Runner = runner or _subprocess_runner
        self._cache_dir = cache_dir
        self._executable = executable
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    # --- cache ---------------------------------------------------------------

    def _cache_path(self, request: ProviderRequest) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"{request.cache_key()}.json"

    def _read_cache(self, request: ProviderRequest) -> CompletionResult | None:
        path = self._cache_path(request)
        if path is None or not path.exists():
            return None
        with path.open(encoding="utf-8") as fh:
            doc = json.load(fh)
        # Entries written before finish_reason was stored default to stop, and the cap
        # check runs again, so a splice cached before the fix still replays as length.
        text, finish = _honest_finish(
            request, doc["text"], int(doc["output_tokens"]), doc.get("finish_reason", "stop")
        )
        return CompletionResult(
            model_id=request.model_id,
            model_revision=request.model_revision,
            text=text,
            finish_reason=finish,
            input_tokens=doc["input_tokens"],
            output_tokens=doc["output_tokens"],
            harness_overhead_tokens=doc["harness_overhead_tokens"],
            # Already paid once. Billing it again would double count the same spend.
            cost_usd=0.0,
            usage_source="fixture",
            execution_mode="live",
            timings=Timings(),
        )

    def _write_cache(self, request: ProviderRequest, result: CompletionResult) -> None:
        path = self._cache_path(request)
        if path is None:
            return
        with path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "text": result.text,
                    "finish_reason": result.finish_reason,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "harness_overhead_tokens": result.harness_overhead_tokens,
                    "cost_usd_first_call": result.cost_usd,
                    "model_id": request.model_id,
                },
                fh,
            )

    # --- generation ----------------------------------------------------------

    def _argv(self, request: ProviderRequest) -> list[str]:
        prompt = self._render_prompt(request)
        return [
            self._executable,
            *BASE_FLAGS,
            "--model",
            request.model_id,
            "--system-prompt",
            SYSTEM_PROMPT,
            prompt,
        ]

    @staticmethod
    def _render_prompt(request: ProviderRequest) -> str:
        """Flatten the messages. System messages are prepended as data, clearly fenced,
        so a system instruction cannot be mistaken for the harness's own system prompt."""
        parts: list[str] = []
        for message in request.messages:
            role = message["role"]
            if role == "system":
                parts.append(f"[context]\n{message['content']}\n[/context]")
            elif role == "assistant":
                parts.append(f"[previous assistant turn]\n{message['content']}")
            else:
                parts.append(message["content"])
        if request.response_format is not None:
            parts.append(_format_instruction(request.response_format))
        return "\n\n".join(parts)

    async def generate(self, request: ProviderRequest, deadline: Deadline) -> CompletionResult:
        if deadline.expired():
            msg = "deadline expired before the provider was invoked"
            raise ProviderError(msg)

        cached = self._read_cache(request)
        if cached is not None:
            return cached

        env = {**os.environ, "MAX_THINKING_TOKENS": "0"}
        if request.max_output_tokens is not None:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(request.max_output_tokens)

        # An empty working directory: the CLI would otherwise load project context.
        #
        # Deliberately mkdtemp plus a suppressed cleanup in `finally`, NOT a
        # TemporaryDirectory context manager. Measured on Windows: plugin SessionStart
        # hooks write a .remember directory into this cwd and still hold it when the CLI
        # exits, so the context manager raised PermissionError (WinError 32 / WinError 5)
        # after the model had already answered and been billed. Cleaning up before
        # parsing threw that paid answer away, and PermissionError is not a ProviderError
        # so it killed the whole sweep. Failing to delete a temp directory must never
        # cost a result, and must never abort a run.
        #
        # The deadline is enforced HERE, around the call, not merely checked before it.
        remaining = deadline.remaining()
        cwd = tempfile.mkdtemp(prefix="cognyx-cli-")
        try:
            return await self._invoke(request, env, cwd, remaining)
        finally:
            with contextlib.suppress(OSError):
                shutil.rmtree(cwd)

    async def _invoke(
        self,
        request: ProviderRequest,
        env: dict[str, str],
        cwd: str,
        remaining: float,
    ) -> CompletionResult:
        try:
            code, stdout, stderr = await asyncio.wait_for(
                self._runner(self._argv(request), cwd, env), timeout=remaining
            )
        except TimeoutError as exc:
            msg = (
                f"deadline exceeded after {remaining:.1f}s waiting on the claude CLI "
                f"for model={request.model_id}"
            )
            raise ProviderError(msg) from exc

        # Parse BEFORE judging the exit code. A hook that fails AFTER the model has answered
        # (measured here: a plugin SessionEnd hook) makes the CLI exit 1 with the complete
        # envelope already on stdout. Checking the code first discarded an answer the user
        # had paid for and scored it as a model failure. The exit code is not ignored: it is
        # overridden only by positive evidence of a complete, non-error envelope.
        try:
            envelope = json.loads(stdout)
        except ValueError as exc:
            msg = (
                f"claude CLI exited {code} and returned unparseable output: {stdout[:200]!r}"
                if code != 0
                else f"claude CLI returned unparseable output: {stdout[:200]!r}"
            )
            raise ProviderError(msg) from exc
        if envelope.get("is_error"):
            msg = f"claude CLI reported an error: {str(envelope.get('result'))[:200]}"
            raise ProviderError(msg)
        if "result" not in envelope or "usage" not in envelope:
            msg = (
                f"claude CLI exited {code} and its envelope is missing result or usage: "
                f"{stderr.strip()[:200]}"
                if code != 0
                else "claude CLI envelope is missing result or usage; refusing to guess"
            )
            raise ProviderError(msg)
        if code != 0:
            log.warning(
                "claude CLI exited %d but returned a complete answer; keeping it. stderr: %s",
                code,
                stderr.strip()[:200],
            )

        usage = envelope["usage"]
        preamble = int(usage.get("cache_creation_input_tokens", 0)) + int(
            usage.get("cache_read_input_tokens", 0)
        )
        output_tokens = int(usage.get("output_tokens", 0))
        text, finish = _honest_finish(
            request,
            str(envelope["result"]),
            output_tokens,
            "length" if envelope.get("stop_reason") == "max_tokens" else "stop",
        )
        result = CompletionResult(
            model_id=request.model_id,
            model_revision=request.model_revision,
            text=text,
            finish_reason=finish,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=output_tokens,
            harness_overhead_tokens=preamble,
            cost_usd=envelope.get("total_cost_usd"),
            usage_source="provider",
            execution_mode="live",
            timings=Timings(
                provider_ms=float(envelope.get("duration_api_ms", 0.0)),
                total_ms=float(envelope.get("duration_ms", 0.0)),
            ),
        )
        self._write_cache(request, result)
        return result

    async def stream(
        self, request: ProviderRequest, deadline: Deadline
    ) -> AsyncIterator[StreamEvent]:
        """Chunked emission of a completed response, not live generation.

        The CLI is invoked per request, so there is no token stream to forward. Saying
        otherwise in the docs or the UI would be a false claim about this provider.
        """
        result = await self.generate(request, deadline)
        yield StreamEvent(delta=result.text)
        yield StreamEvent(finish_reason=result.finish_reason)

    async def health(self) -> HealthStatus:
        try:
            code, out, err = await asyncio.wait_for(
                self._runner(
                    [self._executable, "--version"], tempfile.gettempdir(), dict(os.environ)
                ),
                timeout=30.0,
            )
        except TimeoutError:
            return HealthStatus(
                ok=False, detail="claude --version timed out after 30s", execution_mode="live"
            )
        except OSError as exc:
            return HealthStatus(
                ok=False, detail=f"claude CLI not runnable: {exc}", execution_mode="live"
            )
        if code != 0:
            return HealthStatus(
                ok=False, detail=f"claude --version exited {code}", execution_mode="live"
            )
        return HealthStatus(ok=True, detail=f"claude CLI {out.strip()[:40]}", execution_mode="live")

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float | None:
        """No price table is hard-coded here.

        The CLI reports list cost per call and that is what the ledger records. A modeled
        per-token column belongs to the reporting layer, which owns the price table and
        must state that the harness preamble is excluded from it (ADR 0001).
        """
        return None
