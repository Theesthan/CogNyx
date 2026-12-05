"""Generate the arithmetic tool-call set: a plausible wrong answer is one slip away.

    python scripts/build_arithmetic_toolcalls.py

Why. The adversarial set moved both models off 1.000, but across 80 tool-call items haiku
produced ZERO schema-valid-but-wrong outputs; its only failure was malformed JSON, which
the validators caught and escalated. The failure that defeats structural verification was
therefore unmeasured, not disproven. Multi-step arithmetic is where a well-formed wrong
value is cheapest to produce: an integer that is off by one carry is exactly as
schema-valid as the right one, so the cascade has nothing to escalate on.

The system prompt asks for ONLY the JSON object, so the model has no VISIBLE scratch space.
It is not without scratch space: measured with a stream-json probe, both models still think
(the CLI ignores MAX_THINKING_TOKENS=0), and that thinking counts against the 256-token cap.

Each template renders the prompt AND computes the key from the same numbers, so the key
cannot drift from the prose. Every item is unambiguous: units, rounding direction and
thresholds are stated, and no input sits exactly on a threshold.

Authored in this repository, CC0, deterministic. Authored ONCE and not tuned after seeing
results: adjusting it to the models afterwards is the leakage that already cost this
project the blindness of one held-out split.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "evalset" / "toolcalls_arithmetic.jsonl"

SYSTEM = (
    "You are an agent that acts by calling tools. Reply with ONLY a JSON object matching "
    "the given schema. No prose, no explanation, no code fences."
)

# Only keywords BOTH the gateway's validator and the eval scorer accept.
SHARED_KEYWORDS = frozenset({"type", "required", "properties", "items", "enum"})

KiB = 1024
MiB = 1024 * KiB
GiB = 1024 * MiB

# A template turns one parameter tuple into (prompt, the literal args, the computed value).
Rendered = tuple[str, dict[str, Any], Any]
Template = Callable[..., Rendered]


def _dollars(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"


def _listing(values: list[int]) -> str:
    words = [str(v) for v in values]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _duration(seconds: int) -> str:
    parts = zip(("hour", "minute", "second"),
                (seconds // 3600, seconds % 3600 // 60, seconds % 60), strict=True)
    return " ".join(f"{n} {unit}{'' if n == 1 else 's'}" for unit, n in parts if n)


def invoice(customer: str, lines: list[tuple[int, int]], credit: int) -> Rendered:
    bought = ", ".join(f"{q} units at {_dollars(p)}" for q, p in lines)
    prompt = (f'Invoice customer "{customer}" for {bought}, minus a {_dollars(credit)} credit. '
              "Set total_cents to the amount due, in cents.")
    return prompt, {"customer": customer}, sum(q * p for q, p in lines) - credit


def stock(sku: str, start: int, deliveries: list[int], orders: list[int], damaged: int) -> Rendered:
    prompt = (f'SKU "{sku}" started the week with {start} units. Deliveries of '
              f"{_listing(deliveries)} units arrived. Orders of {_listing(orders)} units "
              f"shipped. {damaged} units were written off as damaged. Set quantity to the "
              "count at the end of the week.")
    return prompt, {"sku": sku}, start + sum(deliveries) - sum(orders) - damaged


def timeout(command: str, stages: list[int], slack: int) -> Rendered:
    prompt = (f'Run "{command}". Its three stages take '
              f"{_duration(stages[0])}, {_duration(stages[1])}, and {_duration(stages[2])}. "
              "Set timeout_s to the total of the three stages in seconds, plus "
              f"{slack} seconds of slack.")
    return prompt, {"command": command}, sum(stages) + slack


def shards(table: str, counts: list[int], threshold: int) -> Rendered:
    assert threshold not in counts  # noqa: S101 - "more than" must never be a judgement call
    listed = ", ".join(f"s{i} {n}" for i, n in enumerate(counts, start=1))
    prompt = (f'Row counts for the shards of table "{table}": {listed}. Set limit to the '
              f"total row count across the shards holding more than {threshold} rows.")
    return prompt, {"table": table}, sum(n for n in counts if n > threshold)


def event(title: str, base: str, days: int) -> Rendered:
    prompt = (f'Book "{title}" on the day that is {days} days after {base}. Give date as '
              "YYYY-MM-DD.")
    return prompt, {"title": title}, (date.fromisoformat(base) + timedelta(days=days)).isoformat()


def limit(resource: str, gib: int, mib: int, kib: int) -> Rendered:
    prompt = (f'Set the "{resource}" limit to {gib} GiB plus {mib} MiB minus {kib} KiB, '
              "expressed in bytes (1 KiB = 1024 bytes, 1 MiB = 1024 KiB, 1 GiB = 1024 MiB).")
    return prompt, {"resource": resource}, gib * GiB + mib * MiB - kib * KiB


def budget(team: str, total: int, spent: list[int]) -> Rendered:
    remaining = total - sum(spent)
    assert remaining % 3 == 0  # noqa: S101 - "one third" must come out whole
    prompt = (f'Team "{team}" has a budget of {total}. It has spent {_listing(spent)}. Of '
              "what remains, one third is held in reserve. Set amount to the part of the "
              "remainder that is NOT held in reserve.")
    return prompt, {"team": team}, remaining // 3 * 2


def capacity(service: str, per_replica: int, peak: int, spares: int) -> Rendered:
    prompt = (f'Each "{service}" replica handles {per_replica} requests per second. Peak load '
              f"is {peak} requests per second. Set replicas to the smallest number of replicas "
              f"that can serve the peak, plus {spares} spare{'' if spares == 1 else 's'}.")
    return prompt, {"service": service}, -(-peak // per_replica) + spares


# group -> (tool, argument types, the computed field, template, five parameter tuples)
GROUPS: dict[str, tuple[str, dict[str, str], str, Template, list[tuple[Any, ...]]]] = {
    "arithmetic/invoice": ("create_invoice", {"customer": "string", "total_cents": "integer"},
                           "total_cents", invoice, [
        ("acme", [(7, 1475), (13, 320), (48, 85)], 1250),
        ("globex", [(19, 2399), (6, 1150), (125, 42)], 3000),
        ("initech", [(37, 899), (4, 15625), (9, 377)], 875),
        ("umbrella", [(23, 1245), (17, 680), (64, 199)], 2500),
        ("hooli", [(58, 315), (11, 4790), (3, 12999)], 1999),
    ]),
    "arithmetic/inventory": ("set_stock", {"sku": "string", "quantity": "integer"},
                             "quantity", stock, [
        ("WID-204", 412, [96, 145], [37, 58, 211], 9),
        ("GAD-118", 1287, [340, 75, 512], [403, 266, 98, 147], 23),
        ("BOLT-9", 5064, [1200], [873, 1419, 655], 41),
        ("NUT-33", 739, [288, 288, 96], [415, 302], 17),
        ("CAB-7", 2210, [64, 731, 418], [990, 57, 1203, 86], 12),
    ]),
    "arithmetic/duration": ("run_command", {"command": "string", "timeout_s": "integer"},
                            "timeout_s", timeout, [
        ("make release", [3877, 770, 48], 90),
        ("pytest -x", [1385, 2719, 7322], 120),
        ("npm run build", [595, 3601, 1834], 45),
        ("cargo test", [9876, 412, 63], 300),
        ("terraform apply", [5444, 1999, 777], 60),
    ]),
    "arithmetic/lookup": ("db_query", {"table": "string", "limit": "integer"},
                          "limit", shards, [
        ("events", [1834, 977, 2410, 655, 1290, 1003], 1000),
        ("orders", [512, 4870, 2999, 3001, 77, 1450, 3120], 3000),
        ("sessions", [12045, 9988, 10001, 7350, 15402], 10000),
        ("invoices", [640, 81, 1499, 233, 502, 1501, 499], 500),
        ("users", [2750, 2249, 2251, 980, 3105, 1760], 2250),
    ]),
    "arithmetic/calendar": ("schedule_event", {"title": "string", "date": "string"},
                            "date", event, [
        ("Launch review", "2026-11-19", 47),
        ("Audit", "2027-02-11", 30),
        ("Renewal", "2028-02-20", 10),
        ("Retro", "2026-12-28", 100),
        ("Offsite", "2027-07-31", 62),
    ]),
    "arithmetic/units": ("set_limit", {"resource": "string", "bytes": "integer"},
                         "bytes", limit, [
        ("upload", 3, 512, 200),
        ("cache", 1, 900, 1536),
        ("heap", 6, 37, 4096),
        ("disk-quota", 12, 768, 333),
        ("buffer", 2, 1, 1023),
    ]),
    "arithmetic/budget": ("transfer_budget", {"team": "string", "amount": "integer"},
                          "amount", budget, [
        ("platform", 84000, [23450, 9874]),
        ("data", 125000, [41275, 18350, 6002]),
        ("security", 47500, [12980, 3506]),
        ("mobile", 260000, [99999, 45001, 4]),
        ("growth", 73300, [15625, 22450, 2]),
    ]),
    "arithmetic/capacity": ("scale_service", {"service": "string", "replicas": "integer"},
                            "replicas", capacity, [
        ("api", 340, 7821, 2),
        ("worker", 125, 5000, 3),
        ("gateway", 1150, 26449, 1),
        ("search", 75, 3001, 4),
        ("ingest", 480, 15359, 2),
    ]),
}


def schema(tool: str, args: dict[str, str]) -> dict[str, Any]:
    properties: dict[str, Any] = {"tool": {"type": "string", "enum": [tool]}}
    properties.update({name: {"type": kind} for name, kind in args.items()})
    return {"type": "object", "properties": properties, "required": ["tool", *args]}


def build() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for group, (tool, arg_types, field, template, cases) in GROUPS.items():
        spec = schema(tool, arg_types)
        assert not set(spec) - SHARED_KEYWORDS  # noqa: S101 - both validators must accept it
        for index, params in enumerate(cases, start=1):
            prompt, literal, value = template(*params)
            items.append(
                {
                    "id": f"arith-{tool.replace('_', '-')}-{index:02d}",
                    "task": "toolcall",
                    "group": group,
                    "adversary": "derived",
                    "derived_fields": [field],
                    "distractors": [],
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    "max_output_tokens": 256,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": tool, "schema": spec},
                    },
                    "check": {
                        "kind": "json_schema",
                        "schema": spec,
                        "expected_fields": {"tool": tool, **literal, field: value},
                    },
                    "source": "authored-in-repo",
                    "license": "CC0-1.0 (authored for this repository)",
                }
            )
    return items


def main() -> int:
    items = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(i, sort_keys=True, ensure_ascii=True) for i in items) + "\n"
    OUT.write_text(body, encoding="utf-8", newline="\n")
    print(f"wrote {len(items)} items to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
