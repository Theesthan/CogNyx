"""Run the held-out evaluation set against one baseline and write a provenanced report.

    python scripts/run_eval.py --target strong-only --limit 8 --concurrency 4
    python scripts/run_eval.py --target small-only
    python scripts/run_eval.py --target replay          # no tokens spent

COST: every live item is one Claude CLI call: about 21 s of wall clock and, per
docs/adr/0001, roughly 19.6k input tokens of harness preamble that never cache-reuses.
A full 120-item run is 120 calls. `--limit` exists so a pilot comes first, and the
adapter's disk cache under artifacts/provider_cache makes any rerun free.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import load_manifest, load_settings  # noqa: E402
from app.providers.claude_cli import ClaudeCliAdapter  # noqa: E402
from app.providers.replay import ReplayAdapter  # noqa: E402
from app_eval.runner import (  # noqa: E402
    evalset_sha256,
    load_evalset,
    run_items,
    select_pilot,
    write_report,
)

CACHE_DIR = ROOT / "artifacts" / "provider_cache"


def pick_model(target: str) -> tuple[str, str]:
    settings = load_settings()
    if target == "strong-only":
        return settings.strong_model, "live"
    if target == "small-only":
        return settings.small_model, "live"
    if target == "replay":
        return settings.strong_model, "replay"
    msg = f"unknown target {target!r}"
    raise SystemExit(msg)


async def main_async(args: argparse.Namespace) -> int:
    entries = load_evalset()
    if args.tasks:
        wanted = set(args.tasks.split(","))
        entries = [e for e in entries if e["task"] in wanted]
    entries = select_pilot(entries, args.limit)

    model_id, mode = pick_model(args.target)
    if mode == "replay":
        provider = ReplayAdapter()
        fixtures = ROOT / "data" / "fixtures"
        if fixtures.exists():
            provider.load_dir(fixtures)
        adapter = provider
    else:
        adapter = ClaudeCliAdapter(cache_dir=CACHE_DIR)

    manifest = load_manifest()
    revision = str(manifest.get("model_revision", "cli-unversioned"))

    print(f"target={args.target} model={model_id} mode={mode} items={len(entries)} "
          f"concurrency={args.concurrency}")
    if mode == "live":
        print(f"this will make {len(entries)} live CLI calls; cached ones are free")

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
    path = write_report(
        rows,
        target=args.target,
        model_id=model_id,
        execution_mode=mode,
        evalset_sha256=evalset_sha256(),
    )

    from app_eval.scoring import aggregate

    summary = aggregate(rows)
    print(f"\nwrote {path}")
    print(f"n={summary['n']} micro={summary['micro']:.3f} macro={summary['macro']:.3f} "
          f"failures={summary['failures']}")
    for task, stats in sorted(summary["per_task"].items()):
        print(f"  {task:5s} {stats['score']:.3f}  (n={stats['n']})")
    print("\nThis is a measured result on this eval set and this pair only. It is not a "
          "claim about any other workload (docs/DATA_NOTES.md).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", required=True, choices=["strong-only", "small-only", "replay"]
    )
    parser.add_argument("--limit", type=int, default=0, help="pilot size, spread across tasks")
    parser.add_argument("--tasks", default="", help="comma separated: qa,code,math,json")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--deadline", type=float, default=300.0, help="per-call seconds before kill"
    )
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
