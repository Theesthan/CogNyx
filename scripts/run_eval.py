"""Run the held-out evaluation set against one baseline and write a provenanced report.

    python scripts/run_eval.py --target strong-only --limit 8 --concurrency 4
    python scripts/run_eval.py --target small-only
    python scripts/run_eval.py --target cascade         # CogNyx itself: draft, verify, escalate
    python scripts/run_eval.py --target replay          # no tokens spent

Run the arms in the order small-only, strong-only, cascade: the cascade makes exactly the
same provider calls the first two already made, so the disk cache serves them and the third
arm costs nothing.

COST: every live item is one Claude CLI call: about 21 s of wall clock and, per
docs/adr/0001, roughly 19.6k input tokens of harness preamble that never cache-reuses.
A full 120-item run is 120 calls. `--limit` exists so a pilot comes first, and the
adapter's disk cache under artifacts/provider_cache makes any rerun free.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import load_manifest, load_settings  # noqa: E402
from app.providers.claude_cli import ClaudeCliAdapter  # noqa: E402
from app.providers.replay import ReplayAdapter  # noqa: E402
from app_eval.cascade_arm import build_cascade_arm  # noqa: E402
from app_eval.ledger_export import export_arm  # noqa: E402
from app_eval.runner import (  # noqa: E402
    EVALSET,
    evalset_sha256,
    load_evalset,
    provider_request_for,
    run_items,
    select_pilot,
    with_thinking_allowance,
    write_report,
)
from app_eval.structured import structured_evidence  # noqa: E402

CACHE_DIR = ROOT / "artifacts" / "provider_cache"


def pick_model(target: str) -> tuple[str, str]:
    settings = load_settings()
    if target == "strong-only":
        return settings.strong_model, "live"
    if target == "small-only":
        return settings.small_model, "live"
    if target == "cascade":
        # The served model varies per item; the report names the arm, and every row already
        # carries the model that actually answered it.
        return f"cascade[{settings.small_model}->{settings.strong_model}]", "live"
    if target == "replay":
        return settings.strong_model, "replay"
    msg = f"unknown target {target!r}"
    raise SystemExit(msg)


def write_gate_evidence(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    entries: list[dict[str, Any]],
    arm: Any,
    model_id: str,
    revision: str,
    mode: str,
) -> None:
    """Publish what scripts/self_evaluation.py reads for G4, G5 and G7.

    Synchronous on purpose: these are one-off writes after every call has already finished,
    and keeping them out of the async body leaves no blocking file I/O on the event loop.

    The gates read AttemptRecords, not eval reports. Writing the arm through the real Ledger
    means G4 and G5 grade the same row shape production writes, and a rejected draft becomes
    a row of its own, because it was paid for.
    """
    keys = {str(e["id"]): provider_request_for(e, model_id, revision).cache_key() for e in entries}
    labels = export_arm(
        args.ledger, rows, attempts=(arm.attempts if arm is not None else None), keys=keys
    )
    Path(args.labels or f"{args.ledger}.labels.json").write_text(
        json.dumps(labels, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote ledger {args.ledger} with {len(labels)} labelled requests")
    # Measured with the SHIPPED validator, against the constraint the request actually
    # declared. app_eval/structured.py states what that does and does not certify.
    g7 = structured_evidence(rows, declared={"type": "json_object"}, mode=mode)
    if g7["total"]:
        (ROOT / "reports" / "structured_eval.json").write_text(
            json.dumps(g7, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"wrote G7 evidence: {g7['schema_compliant']}/{g7['successful']} served "
            f"structured responses compliant with what they declared "
            f"({', '.join(g7['declared_response_formats'])})"
        )


async def main_async(args: argparse.Namespace) -> int:
    evalset = Path(args.evalset) if args.evalset else EVALSET
    entries = load_evalset(evalset)
    if args.tasks:
        wanted = set(args.tasks.split(","))
        entries = [e for e in entries if e["task"] in wanted]
    entries = with_thinking_allowance(select_pilot(entries, args.limit), args.thinking_allowance)

    model_id, mode = pick_model(args.target)
    arm = None
    if mode == "replay":
        provider = ReplayAdapter()
        fixtures = ROOT / "data" / "fixtures"
        if fixtures.exists():
            provider.load_dir(fixtures)
        adapter = provider
    elif args.target == "cascade":
        # One shared adapter: both roles hit the same disk cache, so an item the small-only
        # and strong-only arms already paid for is free here.
        cli = ClaudeCliAdapter(cache_dir=CACHE_DIR)
        settings = load_settings()
        arm = build_cascade_arm(cli, cli, settings.small_model, settings.strong_model)
        adapter = arm
    else:
        adapter = ClaudeCliAdapter(cache_dir=CACHE_DIR)

    manifest = load_manifest()
    revision = str(manifest.get("model_revision", "cli-unversioned"))

    print(f"evalset={evalset.name} sha={evalset_sha256(evalset)[:12]}")
    print(f"target={args.target} model={model_id} mode={mode} items={len(entries)} "
          f"concurrency={args.concurrency}")
    if mode == "live":
        calls = "up to 2 live CLI calls per item" if arm else f"{len(entries)} live CLI calls"
        print(f"this will make {calls}; cached ones are free")

    def progress(done: int, total: int, row: dict[str, object]) -> None:
        mark = "ok " if row["status"] == "ok" else "ERR"
        score = row["score"]
        print(
            f"[{done:3d}/{total}] {mark} {str(row['id']):22s} score={score:.2f} "
            f"{str(row['detail'])[:60]}",
            flush=True,
        )

    rows = await run_items(
        entries,
        adapter,
        model_id=model_id,
        model_revision=revision,
        concurrency=args.concurrency,
        deadline_s=args.deadline,
        on_done=progress,
    )
    extra = None
    if arm is not None:
        # Per-attempt rows with the model that made each one. The summed per-item row cannot
        # be priced (its tokens span two models) and the as-metered column cannot compare
        # arms (a cached call reports 0.0), so the modeled comparison is built from these.
        extra = {
            "cascade": {
                "accepted_small": arm.accepted_small,
                "escalated": arm.escalated,
                "strong_direct": arm.strong_direct,
                "attempts": arm.attempts,
                "note": (
                    "accepted_small: drafted, verified, served. escalated: drafted, "
                    "REJECTED, then the strong model, so the draft was paid for and "
                    "discarded. strong_direct: never drafted, because the router refuses a "
                    "task no validator can check, so no draft tokens were spent (PRD J04)."
                ),
            }
        }
    # Recorded even at 0: a report that omits its budget condition cannot be compared.
    extra = {**(extra or {}), "thinking_allowance_tokens": args.thinking_allowance}
    path = write_report(
        rows,
        target=args.target,
        model_id=model_id,
        execution_mode=mode,
        evalset_sha256=evalset_sha256(evalset),
        extra=extra,
    )

    if args.ledger:
        write_gate_evidence(args, rows, entries, arm, model_id, revision, mode)

    from app_eval.scoring import aggregate

    summary = aggregate(rows)
    print(f"\nwrote {path}")
    print(f"n={summary['n']} micro={summary['micro']:.3f} macro={summary['macro']:.3f} "
          f"failures={summary['failures']}")
    for task, stats in sorted(summary["per_task"].items()):
        print(f"  {task:5s} {stats['score']:.3f}  (n={stats['n']})")
    if arm is not None:
        total = arm.accepted_small + arm.escalated + arm.strong_direct
        print(
            f"\ncascade over {total} items: {arm.accepted_small} drafts accepted, "
            f"{arm.escalated} drafted then escalated, {arm.strong_direct} straight to strong."
        )
        print(
            "The router refuses to draft a task no validator can check, so an unverifiable "
            "item spends NO draft tokens: that is a direct strong route, not an escalation "
            "(PRD J04). It is also why the saving is bounded by how much of the task mix is "
            "machine-checkable."
        )
    print("\nThis is a measured result on this eval set and this pair only. It is not a "
          "claim about any other workload (docs/DATA_NOTES.md).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        required=True,
        choices=["strong-only", "small-only", "cascade", "replay"],
    )
    parser.add_argument("--limit", type=int, default=0, help="pilot size, spread across tasks")
    parser.add_argument("--tasks", default="", help="comma separated: qa,code,math,json")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--deadline", type=float, default=300.0, help="per-call seconds before kill"
    )
    parser.add_argument("--ledger", default="", help="also write a ledger for the gates")
    parser.add_argument("--labels", default="", help="where to write {request_id: score}")
    parser.add_argument(
        "--evalset", default="", help="an alternate eval set (default: the chat-shaped one)"
    )
    parser.add_argument(
        "--thinking-allowance",
        type=int,
        default=0,
        help="extra output tokens on every item's cap, for thinking the CLI cannot disable",
    )
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
