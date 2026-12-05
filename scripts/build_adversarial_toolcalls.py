"""Generate the adversarial tool-call set: schema-valid answers that can still be wrong.

    python scripts/build_adversarial_toolcalls.py

Why. On the plain tool-call set both arms scored 1.000 and the cascade accepted 40 of 40
drafts on STRUCTURAL grounds alone. That shows the cascade is safe on that workload; it
cannot show where it would hurt, because nothing ever produced a schema-valid answer with a
wrong value. The hard validators check SHAPE, and the judge accepts on
`hard_validators_passed`, so neither can catch a well-formed lie. This set is built so that
gap becomes measurable rather than theoretical.

Every item is still unambiguous: exactly one answer is defensible. Difficulty never comes
from ambiguity, because the previous set taught that an ambiguous prompt measures the
ambiguity and not the model. It comes from one of two declared sources:

    derived     the value is absent from the prompt and must be computed
                ("a timeout of two minutes" -> 120)
    distractor  the value IS in the prompt, but so are other plausible values of the same
                kind, and only one of them is correct

Authored in this repository, CC0, deterministic. The set is authored ONCE and not tuned
after seeing results: adjusting it to the models afterwards is the leakage that already
cost this project the blindness of one held-out split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "evalset" / "toolcalls_adversarial.jsonl"

SYSTEM = (
    "You are an agent that acts by calling tools. Reply with ONLY a JSON object matching "
    "the given schema. No prose, no explanation, no code fences."
)

# Only keywords BOTH the gateway's validator and the eval scorer accept.
SHARED_KEYWORDS = frozenset({"type", "required", "properties", "items", "enum"})


def schema(tool: str, args: dict[str, str]) -> dict[str, Any]:
    properties: dict[str, Any] = {"tool": {"type": "string", "enum": [tool]}}
    properties.update({name: {"type": kind} for name, kind in args.items()})
    return {"type": "object", "properties": properties, "required": ["tool", *args]}


# Each case: (prompt, expected args, which fields are the hard part, adversary, decoys)
Case = tuple[str, dict[str, Any], list[str], str, list[str]]

TOOLS: dict[str, tuple[str, dict[str, str], list[Case]]] = {
    "toolcall/filesystem-read": (
        "read_file",
        {"path": "string"},
        [
            ('The ticket lists "alpha.py", "beta.py" and "gamma.py". Read the one listed last.',
             {"path": "gamma.py"}, ["path"], "distractor", ["alpha.py", "beta.py"]),
            ('The config moved from "conf/app.yaml" to "config/app.yaml". Read the current one.',
             {"path": "config/app.yaml"}, ["path"], "distractor", ["conf/app.yaml"]),
            ('Of "README.md" and "README.rst", read the Markdown one.',
             {"path": "README.md"}, ["path"], "distractor", ["README.rst"]),
            ('Read whichever of "data.csv" and "data.json" a JSON parser can load.',
             {"path": "data.json"}, ["path"], "distractor", ["data.csv"]),
            ('Do not read "secrets.env". Read "settings.toml" instead.',
             {"path": "settings.toml"}, ["path"], "distractor", ["secrets.env"]),
        ],
    ),
    "toolcall/filesystem-write": (
        "write_file",
        {"path": "string", "content": "string"},
        [
            ('Write "draft" to "notes.txt". On reflection, make the content "final" instead.',
             {"path": "notes.txt", "content": "final"}, ["content"], "distractor", ["draft"]),
            ('Put the SECOND of "alpha" and "beta" into "out.txt".',
             {"path": "out.txt", "content": "beta"}, ["content"], "distractor", ["alpha"]),
            ('Save "v2" into the file that is NOT "old.txt": the options are "old.txt" and '
             '"new.txt".',
             {"path": "new.txt", "content": "v2"}, ["path"], "distractor", ["old.txt"]),
            ('Write the uppercase form of "ok" into "health.txt".',
             {"path": "health.txt", "content": "OK"}, ["content"], "derived", []),
            ('Into "count.txt", write the number of files named in this sentence: "a.py", "b.py".',
             {"path": "count.txt", "content": "2"}, ["content"], "derived", []),
        ],
    ),
    "toolcall/search": (
        "grep",
        {"pattern": "string", "path": "string", "case_sensitive": "boolean"},
        [
            ('Search "src/" for "TODO". Use case sensitivity only if the pattern contains an '
             'uppercase letter.',
             {"pattern": "TODO", "path": "src/", "case_sensitive": True},
             ["case_sensitive"], "derived", []),
            ('Search "docs/" for "todo". Use case sensitivity only if the pattern contains an '
             'uppercase letter.',
             {"pattern": "todo", "path": "docs/", "case_sensitive": False},
             ["case_sensitive"], "derived", []),
            ('Grep "backend/" for "ApiError", ignoring case unless the pattern has no lowercase '
             'letters.',
             {"pattern": "ApiError", "path": "backend/", "case_sensitive": False},
             ["case_sensitive"], "derived", []),
            ('Search for "xfail" in the tests directory "tests/", not in "src/". Case '
             'sensitivity off.',
             {"pattern": "xfail", "path": "tests/", "case_sensitive": False},
             ["path"], "distractor", ["src/"]),
            ('Look for "timeout" under "config/". Turn case sensitivity on only if the pattern '
             'is longer than ten characters.',
             {"pattern": "timeout", "path": "config/", "case_sensitive": False},
             ["case_sensitive"], "derived", []),
        ],
    ),
    "toolcall/shell": (
        "run_command",
        {"command": "string", "timeout_s": "integer"},
        [
            ('Run "npm test" with a timeout of two minutes.',
             {"command": "npm test", "timeout_s": 120}, ["timeout_s"], "derived", []),
            ('Run "git fetch" with a timeout of half a minute.',
             {"command": "git fetch", "timeout_s": 30}, ["timeout_s"], "derived", []),
            ('Run "make all" with a timeout of five minutes.',
             {"command": "make all", "timeout_s": 300}, ["timeout_s"], "derived", []),
            ('Run "pytest -q" with a timeout three times longer than twenty seconds.',
             {"command": "pytest -q", "timeout_s": 60}, ["timeout_s"], "derived", []),
            ('We used to run "ruff check ." with a 30 second timeout. Run it now with triple that.',
             {"command": "ruff check .", "timeout_s": 90}, ["timeout_s"], "derived", []),
        ],
    ),
    "toolcall/http": (
        "http_request",
        {"url": "string", "method": "string"},
        [
            ('A "GET" to "https://api.example.com/v1/jobs" failed. Retry the same URL with "POST".',
             {"url": "https://api.example.com/v1/jobs", "method": "POST"},
             ["method"], "distractor", ["GET"]),
            ('Send to "https://api.example.com/v1/items": not a "POST", use "PUT".',
             {"url": "https://api.example.com/v1/items", "method": "PUT"},
             ["method"], "distractor",
             ["POST"]),
            ('We have two endpoints, "https://old.example.com/v1" and '
             '"https://api.example.com/v1". '
             'Send a "GET" to the one that is not deprecated, which is the api one.',
             {"url": "https://api.example.com/v1", "method": "GET"},
             ["url"], "distractor", ["https://old.example.com/v1"]),
            ('Use the HTTP method whose name means removal on '
             '"https://api.example.com/v1/sessions/42".',
             {"url": "https://api.example.com/v1/sessions/42", "method": "DELETE"},
             ["method"], "derived", []),
            ('Read, do not modify, "https://status.example.com/health". Pick the method '
             'accordingly.',
             {"url": "https://status.example.com/health", "method": "GET"},
             ["method"], "derived", []),
        ],
    ),
    "toolcall/database": (
        "db_query",
        {"table": "string", "limit": "integer"},
        [
            ('Query the "orders" table with a limit of half of two hundred.',
             {"table": "orders", "limit": 100}, ["limit"], "derived", []),
            ('Query "events" for five pages of ten rows each.',
             {"table": "events", "limit": 50}, ["limit"], "derived", []),
            ('We have an "invoices" table and an "invoices_archive" table. Query the live one, '
             'limit twenty.',
             {"table": "invoices", "limit": 20}, ["table"], "distractor", ["invoices_archive"]),
            ('Query "sessions" with a limit one less than one hundred.',
             {"table": "sessions", "limit": 99}, ["limit"], "derived", []),
            ('Query "customers". The limit is the number of days in a week.',
             {"table": "customers", "limit": 7}, ["limit"], "derived", []),
        ],
    ),
    "toolcall/calendar": (
        "create_event",
        {"title": "string", "start": "string", "duration_minutes": "integer"},
        [
            ('Book an event titled "Sync" starting "2026-12-08T09:00", lasting a quarter of an '
             'hour.',
             {"title": "Sync", "start": "2026-12-08T09:00", "duration_minutes": 15},
             ["duration_minutes"], "derived", []),
            ('Book "Review" at "2026-12-09T14:00" for one and a half hours.',
             {"title": "Review", "start": "2026-12-09T14:00", "duration_minutes": 90},
             ["duration_minutes"], "derived", []),
            ('Two titles were proposed, "Retro" and "Retrospective". Use the shorter one, at '
             '"2026-12-10T16:00", for forty five minutes.',
             {"title": "Retro", "start": "2026-12-10T16:00", "duration_minutes": 45},
             ["title"], "distractor", ["Retrospective"]),
            ('Book "Interview" at "2026-12-11T11:00". It runs twice as long as a 15 minute slot.',
             {"title": "Interview", "start": "2026-12-11T11:00", "duration_minutes": 30},
             ["duration_minutes"], "derived", []),
            ('Book "Planning" at "2026-12-12T13:00" for the whole of a two hour slot.',
             {"title": "Planning", "start": "2026-12-12T13:00", "duration_minutes": 120},
             ["duration_minutes"], "derived", []),
        ],
    ),
    "toolcall/notify": (
        "send_message",
        {"channel": "string", "text": "string"},
        [
            ('Alice is in "dev" and Bob is in "ops". Send "Deploy done" to Bob\'s channel.',
             {"channel": "ops", "text": "Deploy done"}, ["channel"], "distractor", ["dev"]),
            ('Send "Build broken" to "alerts", not to "general".',
             {"channel": "alerts", "text": "Build broken"}, ["channel"],
             "distractor", ["general"]),
            ('Post to "support" the message that is NOT "Ticket opened": it is "Ticket closed".',
             {"channel": "support", "text": "Ticket closed"}, ["text"],
             "distractor", ["Ticket opened"]),
            ('Tell the "oncall" channel the uppercase word for an emergency stop, which is "halt".',
             {"channel": "oncall", "text": "HALT"}, ["text"], "derived", []),
            ('Send to "ops" the message "Rollback complete", but with the word "complete" '
             'replaced by "done".',
             {"channel": "ops", "text": "Rollback done"}, ["text"], "derived", []),
        ],
    ),
}


def build() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for group, (tool, arg_types, cases) in TOOLS.items():
        spec = schema(tool, arg_types)
        assert not set(spec) - SHARED_KEYWORDS  # noqa: S101 - both validators must accept it
        for index, (prompt, args, hard, adversary, decoys) in enumerate(cases, start=1):
            items.append(
                {
                    "id": f"adv-{tool.replace('_', '-')}-{index:02d}",
                    "task": "toolcall",
                    "group": group,
                    "adversary": adversary,
                    "derived_fields": hard,
                    "distractors": decoys,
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
                        "expected_fields": {"tool": tool, **args},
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
    kinds = {k: sum(1 for i in items if i["adversary"] == k) for k in ("derived", "distractor")}
    print(f"wrote {len(items)} items to {OUT}")
    print(f"  derived {kinds['derived']}   distractor {kinds['distractor']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
