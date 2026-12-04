"""Collect labeled (small, strong) pairs through the frozen ClaudeCliAdapter (PRD J03).

COST WARNING. Every call spends real subscription tokens and takes about 21 s (ADR 0001).
This script is capped at a PILOT: 30 prompts, so at most 60 calls, at concurrency 4 or less.
A larger collection needs --allow-large and is the maintainer's decision, not an agent's.

Both models see the SAME prompt and the SAME configuration. Each call is appended to a calls
file as soon as it finishes, and the adapter has a disk cache, so a rerun or a crash recovery
costs nothing. Labels come from the deterministic rubrics in app/router/labeling.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.providers.base import CompletionResult, Deadline, ProviderError, ProviderRequest  # noqa: E402
from app.providers.claude_cli import ClaudeCliAdapter  # noqa: E402
from app.router.labeling import build_pair  # noqa: E402

SMALL, STRONG = "claude-haiku-5-5", "claude-sonnet-5-5"
REVISION = "cli-unversioned"
PILOT_MAX_PROMPTS = 30
PILOT_MAX_CONCURRENCY = 4
CALL_TIMEOUT_S = 300.0


async def isolated_runner(argv: list[str], cwd: str, env: dict[str, str]) -> tuple[int, str, str]:
    """Run the CLI in a private empty directory this runner owns, ignoring the `cwd` the
    adapter offers. On Windows the adapter's own temporary directory can still be held open
    by the exiting CLI when the adapter tries to delete it, which raises PermissionError and
    DISCARDS an already-paid result (observed: 5 calls lost). The adapter is frozen, so the
    fix lives here, behind its public `runner` seam. The directory stays empty, as the CLI
    needs, and is removed best-effort afterwards."""
    work = Path(tempfile.mkdtemp(prefix="cognyx-pair-"))
    try:
        proc = await asyncio.create_subprocess_exec(  # noqa: S603
            *argv,
            cwd=str(work),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def provider_request(prompt: dict[str, Any], model: str) -> ProviderRequest:
    fmt = {"type": "json_object"} if prompt["task"] == "json" else None
    return ProviderRequest(
        model_id=model,
        model_revision=REVISION,
        messages=[{"role": "user", "content": prompt["prompt"]}],
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=512,
        stop=None,
        response_format=fmt,
    )


def first_call_cost(
    cache_dir: Path, req: ProviderRequest, result: CompletionResult
) -> float | None:
    """A cache hit reports 0.0 so the spend is not double counted. The sidecar keeps what
    the first call really reported, which is the number a cost table needs."""
    if result.usage_source != "fixture":
        return result.cost_usd
    path = cache_dir / f"{req.cache_key()}.json"
    return float(json.loads(path.read_text(encoding="utf-8"))["cost_usd_first_call"])


async def one_call(
    adapter: ClaudeCliAdapter, cache_dir: Path, prompt: dict[str, Any], model: str
) -> dict[str, Any]:
    req = provider_request(prompt, model)
    t0 = time.perf_counter()
    base = {"prompt_id": prompt["prompt_id"], "model_id": model, "model_revision": REVISION}
    try:
        result = await adapter.generate(req, Deadline.after(CALL_TIMEOUT_S))
    except (ProviderError, OSError) as exc:
        return {
            **base,
            "text": "",
            "finish_reason": "error",
            "input_tokens": None,
            "output_tokens": None,
            "harness_overhead_tokens": 0,
            "cost_usd": None,
            "usage_source": "unknown",
            "wall_ms": (time.perf_counter() - t0) * 1000,
            "provider_ms": 0.0,
            "from_cache": False,
            "error": str(exc)[:300],
        }
    return {
        **base,
        "text": result.text,
        "finish_reason": result.finish_reason,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "harness_overhead_tokens": result.harness_overhead_tokens,
        "cost_usd": first_call_cost(cache_dir, req, result),
        "usage_source": "provider",
        "wall_ms": (time.perf_counter() - t0) * 1000,
        "provider_ms": result.timings.provider_ms,
        "from_cache": result.usage_source == "fixture",
        "error": None,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


async def collect(
    prompts: list[dict[str, Any]],
    calls_path: Path,
    cache_dir: Path,
    concurrency: int,
    call_budget: int,
) -> None:
    adapter = ClaudeCliAdapter(runner=isolated_runner, cache_dir=cache_dir)
    done = {(c["prompt_id"], c["model_id"]) for c in load_jsonl(calls_path) if not c["error"]}
    todo = [(p, m) for p in prompts for m in (SMALL, STRONG) if (p["prompt_id"], m) not in done]
    if len(todo) > call_budget:
        print(
            f"refused: {len(todo)} calls needed but the call budget is {call_budget}",
            file=sys.stderr,
        )
        raise SystemExit(2)
    print(f"{len(todo)} calls to make ({len(done)} already recorded), concurrency {concurrency}")
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def worker(prompt: dict[str, Any], model: str) -> None:
        async with sem:
            call = await one_call(adapter, cache_dir, prompt, model)
        async with lock:
            with calls_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(call, sort_keys=True, ensure_ascii=False) + "\n")
        flag = "ERR " if call["error"] else ("hit " if call["from_cache"] else "live")
        print(f"  {flag} {prompt['prompt_id']} {model} {call['wall_ms'] / 1000:.1f}s", flush=True)

    await asyncio.gather(*(worker(p, m) for p, m in todo))


def build_rows(prompts: list[dict[str, Any]], calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest = {(c["prompt_id"], c["model_id"]): c for c in calls if not c["error"]}
    rows = []
    for p in prompts:
        small, strong = latest.get((p["prompt_id"], SMALL)), latest.get((p["prompt_id"], STRONG))
        err = {
            "model_id": "",
            "model_revision": REVISION,
            "text": "",
            "finish_reason": "error",
            "error": "no successful call recorded",
        }
        rows.append(
            build_pair(
                p, small or {**err, "model_id": SMALL}, strong or {**err, "model_id": STRONG}
            )
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/splits/pilot_prompts.jsonl")
    ap.add_argument("--calls", type=Path, default=ROOT / "data/splits/pilot_calls.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/splits/pilot_pairs.jsonl")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data/splits/cli_cache")
    ap.add_argument("--limit", type=int, default=PILOT_MAX_PROMPTS)
    ap.add_argument("--concurrency", type=int, default=PILOT_MAX_CONCURRENCY)
    ap.add_argument(
        "--call-budget",
        type=int,
        default=2 * PILOT_MAX_PROMPTS,
        help="refuse to start if more live calls than this are still needed",
    )
    ap.add_argument(
        "--allow-large", action="store_true", help="maintainer only: lift the pilot caps"
    )
    args = ap.parse_args()
    if not args.allow_large and (
        args.limit > PILOT_MAX_PROMPTS or args.concurrency > PILOT_MAX_CONCURRENCY
    ):
        print(
            f"refused: pilot is capped at {PILOT_MAX_PROMPTS} prompts and concurrency "
            f"{PILOT_MAX_CONCURRENCY}; pass --allow-large to override",
            file=sys.stderr,
        )
        return 2

    prompts = load_jsonl(args.prompts)[: args.limit]
    started = time.perf_counter()
    asyncio.run(collect(prompts, args.calls, args.cache_dir, args.concurrency, args.call_budget))
    wall = time.perf_counter() - started

    calls = [
        c for c in load_jsonl(args.calls) if c["prompt_id"] in {p["prompt_id"] for p in prompts}
    ]
    rows = build_rows(prompts, calls)
    args.out.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
        newline="\n",
    )
    live = [c for c in calls if not c["from_cache"] and not c["error"]]
    cost = sum(c["cost_usd"] or 0.0 for c in calls if not c["error"])
    labeled = [r for r in rows if r["y"] is not None]
    print("--- PILOT collection summary (live mode, Claude CLI, list cost) ---")
    print(
        f"prompts: {len(prompts)}  calls recorded: {len(calls)}  live calls this run: "
        f"{len([c for c in live])}  errors: {sum(1 for c in calls if c['error'])}"
    )
    print(f"total reported first-call cost across recorded calls: ${cost:.4f}")
    print(f"wall clock this invocation: {wall:.1f}s")
    print(
        f"labeled: {len(labeled)}  y=1: {sum(r['y'] == 1 for r in labeled)}  "
        f"y=0: {sum(r['y'] == 0 for r in labeled)}  uncertain: {sum(r['uncertain'] for r in rows)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
