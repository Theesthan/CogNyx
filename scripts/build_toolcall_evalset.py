"""Generate the tool-call eval set: agent turns whose output a validator can check.

    python scripts/build_toolcall_evalset.py

Why. On the chat-shaped set G5 measured 8.6%, and the cause was structural: only 10 of 40
items had output any validator could check, so 30 went straight to the strong model without
ever drafting. An agent's turns are mostly tool calls, which are schema-constrained JSON,
so the verifiable share should be far higher. This set exists to measure that.

What it is NOT. Native `tool_use` blocks: `CompletionResult` is a frozen contract carrying
text, so the adapter refuses a real tool-call turn. These items carry the same payload in
the text channel under a json_schema response format. The mechanism under test is
identical (a deterministic validator licenses acceptance, so the small model is attempted
and its draft verified); the transport is not, and every report says so.

Authored in this repository, CC0. Deterministic: a set nobody can reproduce is not
evidence. Every prompt names its argument values explicitly, because an eval that is
ambiguous about the right answer measures the ambiguity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "evalset" / "toolcalls.jsonl"

SYSTEM = (
    "You are an agent that acts by calling tools. Reply with ONLY a JSON object matching "
    "the given schema. No prose, no explanation, no code fences."
)


# The gateway validates with a real Draft 2020-12 library; the eval scorer uses a small
# hand-rolled allowlist on purpose, because its job is field correctness rather than full
# validity. Their supported sets differ, so this set uses only the INTERSECTION. The first
# draft carried additionalProperties, which the gateway accepts and the scorer rejects, and
# the self-consistency test caught it before a single call was paid for.
SHARED_KEYWORDS = frozenset({"type", "required", "properties", "items", "enum"})


def schema(tool: str, args: dict[str, str]) -> dict[str, Any]:
    """A flat object: the tool name plus its arguments, all required.

    Flat rather than nested because the frozen response_format carries one schema, and a
    nested arguments object buys nothing for what is being measured here. No
    additionalProperties: see SHARED_KEYWORDS. An extra hallucinated argument therefore
    passes the structural check and is caught by field correctness instead, which is where
    the score comes from anyway.
    """
    properties: dict[str, Any] = {"tool": {"type": "string", "enum": [tool]}}
    properties.update({name: {"type": kind} for name, kind in args.items()})
    return {
        "type": "object",
        "properties": properties,
        "required": ["tool", *args],
    }


# group -> (tool, {arg: json type}, [(prompt, expected args), ...])
TOOLS: dict[str, tuple[str, dict[str, str], list[tuple[str, dict[str, Any]]]]] = {
    "toolcall/filesystem-read": (
        "read_file",
        {"path": "string"},
        [
            ('Read the file "src/config.yaml".', {"path": "src/config.yaml"}),
            ('Open "README.md" and show me what is in it.', {"path": "README.md"}),
            ('I need the contents of "tests/test_auth.py".', {"path": "tests/test_auth.py"}),
            ('Show me ".github/workflows/ci.yml".', {"path": ".github/workflows/ci.yml"}),
            ('Load the file "docs/adr/0001-provider.md".', {"path": "docs/adr/0001-provider.md"}),
        ],
    ),
    "toolcall/filesystem-write": (
        "write_file",
        {"path": "string", "content": "string"},
        [
            ('Write the text "hello world" into "notes.txt".',
             {"path": "notes.txt", "content": "hello world"}),
            ('Create "version.txt" containing exactly "1.4.2".',
             {"path": "version.txt", "content": "1.4.2"}),
            ('Save the line "TODO: refactor" into "plan.md".',
             {"path": "plan.md", "content": "TODO: refactor"}),
            ('Put the word "placeholder" into "src/stub.py".',
             {"path": "src/stub.py", "content": "placeholder"}),
            ('Write "OK" into "health.txt".', {"path": "health.txt", "content": "OK"}),
        ],
    ),
    "toolcall/search": (
        "grep",
        {"pattern": "string", "path": "string", "case_sensitive": "boolean"},
        [
            ('Search for the pattern "TODO" under "src/", case sensitive.',
             {"pattern": "TODO", "path": "src/", "case_sensitive": True}),
            ('Find "deprecated" anywhere in "docs/", ignoring case.',
             {"pattern": "deprecated", "path": "docs/", "case_sensitive": False}),
            ('Grep for "ApiError" in "backend/", case sensitive.',
             {"pattern": "ApiError", "path": "backend/", "case_sensitive": True}),
            ('Look for the word "timeout" in "config/", ignoring case.',
             {"pattern": "timeout", "path": "config/", "case_sensitive": False}),
            ('Search "tests/" for the pattern "xfail", case sensitive.',
             {"pattern": "xfail", "path": "tests/", "case_sensitive": True}),
        ],
    ),
    "toolcall/shell": (
        "run_command",
        {"command": "string", "timeout_s": "integer"},
        [
            ('Run the command "npm test" with a 60 second timeout.',
             {"command": "npm test", "timeout_s": 60}),
            ('Execute "git status" with a 10 second timeout.',
             {"command": "git status", "timeout_s": 10}),
            ('Run "ruff check ." allowing 30 seconds.',
             {"command": "ruff check .", "timeout_s": 30}),
            ('Execute "make build" with a timeout of 300 seconds.',
             {"command": "make build", "timeout_s": 300}),
            ('Run "pytest -q" with a 120 second timeout.',
             {"command": "pytest -q", "timeout_s": 120}),
        ],
    ),
    "toolcall/http": (
        "http_request",
        {"url": "string", "method": "string"},
        [
            ('Send a "GET" to "https://api.example.com/v1/users".',
             {"url": "https://api.example.com/v1/users", "method": "GET"}),
            ('Send a "POST" to "https://api.example.com/v1/orders".',
             {"url": "https://api.example.com/v1/orders", "method": "POST"}),
            ('Make a "DELETE" request to "https://api.example.com/v1/sessions/42".',
             {"url": "https://api.example.com/v1/sessions/42", "method": "DELETE"}),
            ('Issue a "PUT" to "https://api.example.com/v1/config".',
             {"url": "https://api.example.com/v1/config", "method": "PUT"}),
            ('Fetch "https://status.example.com/health" with "GET".',
             {"url": "https://status.example.com/health", "method": "GET"}),
        ],
    ),
    "toolcall/database": (
        "db_query",
        {"table": "string", "limit": "integer"},
        [
            ('Query the "orders" table and return at most 50 rows.',
             {"table": "orders", "limit": 50}),
            ('Read up to 10 rows from the "customers" table.',
             {"table": "customers", "limit": 10}),
            ('Fetch 200 rows from the "events" table.', {"table": "events", "limit": 200}),
            ('Get at most 5 rows out of the "invoices" table.',
             {"table": "invoices", "limit": 5}),
            ('Select up to 100 rows from the "sessions" table.',
             {"table": "sessions", "limit": 100}),
        ],
    ),
    "toolcall/calendar": (
        "create_event",
        {"title": "string", "start": "string", "duration_minutes": "integer"},
        [
            ('Create an event titled "Standup" starting "2026-12-08T09:00" for 15 minutes.',
             {"title": "Standup", "start": "2026-12-08T09:00", "duration_minutes": 15}),
            ('Book an event titled "Design Review" at "2026-12-09T14:30" lasting 60 minutes.',
             {"title": "Design Review", "start": "2026-12-09T14:30", "duration_minutes": 60}),
            ('Schedule an event titled "Retro" on "2026-12-10T16:00" for 45 minutes.',
             {"title": "Retro", "start": "2026-12-10T16:00", "duration_minutes": 45}),
            ('Add an event called "Interview" at "2026-12-11T11:00" for 30 minutes.',
             {"title": "Interview", "start": "2026-12-11T11:00", "duration_minutes": 30}),
            ('Put an event titled "Planning" on the calendar at "2026-12-12T13:00" for 90 minutes.',
             {"title": "Planning", "start": "2026-12-12T13:00", "duration_minutes": 90}),
        ],
    ),
    "toolcall/notify": (
        "send_message",
        {"channel": "string", "text": "string"},
        [
            ('Send the message "Deploy finished" to the "releases" channel.',
             {"channel": "releases", "text": "Deploy finished"}),
            ('Post "Build broken" to the "alerts" channel.',
             {"channel": "alerts", "text": "Build broken"}),
            ('Tell the "support" channel "Ticket closed".',
             {"channel": "support", "text": "Ticket closed"}),
            ('Message the "ops" channel with "Rollback complete".',
             {"channel": "ops", "text": "Rollback complete"}),
            ('Send "On call starts now" to the "oncall" channel.',
             {"channel": "oncall", "text": "On call starts now"}),
        ],
    ),
}


def build() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for group, (tool, arg_types, cases) in TOOLS.items():
        spec = schema(tool, arg_types)
        for index, (prompt, args) in enumerate(cases, start=1):
            expected = {"tool": tool, **args}
            items.append(
                {
                    "id": f"{tool.replace('_', '-')}-{index:02d}",
                    "task": "toolcall",
                    "group": group,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    "max_output_tokens": 256,
                    # The schema the MODEL is given. The gateway resolves its hard
                    # constraints from exactly this, which is what makes the item
                    # verifiable and therefore draftable.
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": tool, "schema": spec},
                    },
                    # The schema the SCORER uses: the same object, so the cascade can never
                    # accept a draft the scorer then marks structurally wrong.
                    "check": {
                        "kind": "json_schema",
                        "schema": spec,
                        "expected_fields": expected,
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
    groups = sorted({i["group"] for i in items})
    print(f"wrote {len(items)} items in {len(groups)} groups to {OUT}")
    for group in groups:
        print(f"  {group:28s} {sum(1 for i in items if i['group'] == group)} items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
