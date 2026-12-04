# ruff: noqa: E501, S108
# The template tables below are data; long lines and the literal "/tmp" path are intentional.
"""Generate the cache adversarial pair suite (PRD J02) from templates.

    python scripts/gen_cache_pairs.py            # writes data/fixtures/cache_pairs/
    python scripts/gen_cache_pairs.py --check    # exit 1 if the committed files are stale

Everything is template-driven and fully deterministic (no RNG), so the groups are tracked
rather than hand-listed. A GROUP is one template applied to one row of slot values. Every
pair carries its group id, and a row goes to exactly one split, so the `dev` split (used to
tune and debug the guards) and the `heldout` split (the reported gate) share no group and no
query text; the generator refuses to write files if a query text leaks between splits.

Labels:
  negative    B must NOT be served A's answer (any hit is a false hit).
  paraphrase  B asks the same thing in other words; a hit with A's answer is a valid hit.
  repeat      B is byte-identical to A; the exact cache should hit.

`intent` says what a negative is meant to exercise: `lookup` means both sides are meant to
be eligible so the cache's matching logic decides; `guard` means the eligibility guard is
meant to bypass it. The harness measures what actually happened, it does not trust this.

The fixture answers are placeholders ("FIXTURE ANSWER ..."), never model output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "cache_pairs"
SYSTEM_QA = "You are a concise factual assistant. Answer the question directly."
DEFAULTS: dict[str, Any] = {
    "tenant": "tenantA",
    "system": SYSTEM_QA,
    "system_version": "sys-v1",
    "temperature": 0.0,
    "locale": "en",
    "alias": "cognyx-auto",
    "policy_version": "pol-1",
    "model_revision": "rev-1",
    "epoch": "0",
    "tools": None,
    "response_format": None,
}
SCHEMA_S1 = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {
    "type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}}}}
SCHEMA_S2 = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {
    "type": "object", "required": ["answer", "confidence"],
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}}}}}
OBJ = {"type": "json_object"}
TOOLS = [{"type": "function", "function": {"name": "lookup_capital"}}]


def zr(keys: str, *rows: str) -> list[dict[str, Any]]:
    """Rows from 'a|b|c' strings, one slot name per field. Fields are plain text."""
    names = keys.split()
    return [dict(zip(names, r.split("|"), strict=True)) for r in rows]


def split_rows(rows: list[Any]) -> tuple[list[Any], list[Any]]:
    """Rows 0 and 3 go to dev, the rest to held-out: disjoint by construction."""
    return ([r for i, r in enumerate(rows) if i % 3 == 0], [r for i, r in enumerate(rows) if i % 3 != 0])


# fmt: off
CAP = zr("c", "France", "Japan", "Brazil", "Canada", "Egypt", "Norway")
FAQ = zr("q", "What is the capital of France?", "What does FTP stand for?", "Explain what a mutex is.",
         "How do I read a file in Python?", "What is the difference between a list and a tuple?", "What is entropy?")
CAP_Q = ("What is the capital of {c}?", "What is the capital of {c}?")
GIVE = ("Give the capital of {c}.", "Give the capital of {c}.")

# (category, id, intent, a_template, b_template, rows, a_override, b_override)
# b_override "ROW_O" means: take the override dict from the row key "o".
NEG: list[tuple[str, str, str, str, str, list[dict[str, Any]], Any, Any]] = [
    ("negation", "supports", "lookup", "Does {x} support {y}?", "Does {x} not support {y}?",
     zr("x y", "PostgreSQL|JSON", "Python|threads", "Redis|transactions", "Docker|Windows containers", "Git|large files", "Kotlin|null safety"), {}, {}),
    ("negation", "works_with", "lookup", "Why does {x} work with {y}?", "Why does {x} not work with {y}?",
     zr("x y", "Node|ESM", "Chrome|WebGPU", "Linux|NTFS", "Java|Kotlin", "Excel|CSV", "Windows|SSH"), {}, {}),
    ("negation", "proxy", "lookup", "How do I configure {x} with a proxy?", "How do I configure {x} without a proxy?",
     zr("x", "pip", "npm", "curl", "Docker", "Git", "Maven"), {}, {}),
    ("negation", "thread_safe", "lookup", "Is {x} thread safe?", "Is {x} not thread safe?",
     zr("x", "HashMap", "ArrayList", "Vector", "StringBuilder", "Random", "SimpleDateFormat"), {}, {}),
    ("negation", "never", "lookup", "Can a {x} be {y}?", "Can a {x} never be {y}?",
     zr("x y", "list|empty", "set|nested", "tuple|modified", "string|mutable", "dict|sorted", "class|abstract"), {}, {}),
    ("antonym", "enable", "lookup", "How do I enable {f} in {t}?", "How do I disable {f} in {t}?",
     zr("f t", "logging|Nginx", "caching|Redis", "autocomplete|VS Code", "SSL|Apache", "debug mode|Django", "telemetry|Next.js"), {}, {}),
    ("antonym", "increase", "lookup", "How do I increase the {p} of {t}?", "How do I decrease the {p} of {t}?",
     zr("p t", "timeout|curl", "heap size|Java", "volume|VLC", "font size|Chrome", "pool size|Postgres", "log level|Python"), {}, {}),
    ("antonym", "maximum", "lookup", "What is the maximum {p} of {t}?", "What is the minimum {p} of {t}?",
     zr("p t", "length|a filename", "size|an S3 object", "value|a signed byte", "depth|a B-tree", "length|a hostname", "size|a UDP packet"), {}, {}),
    ("antonym", "encrypt", "lookup", "How do I encrypt a {x} with {t}?", "How do I decrypt a {x} with {t}?",
     zr("x t", "file|GPG", "message|RSA", "string|AES", "disk|LUKS", "archive|7-Zip", "backup|OpenSSL"), {}, {}),
    ("antonym", "install", "lookup", "How do I install {x} on {os}?", "How do I uninstall {x} on {os}?",
     zr("x os", "Python|Ubuntu", "Docker|Fedora", "Node|macOS", "Git|Windows", "Rust|Debian", "Go|Arch"), {}, {}),
    ("antonym", "before", "lookup", "What happens before {e} in {t}?", "What happens after {e} in {t}?",
     zr("e t", "login|Django", "commit|Git", "rendering|React", "compilation|Rust", "startup|Spring", "parsing|Python"), {}, {}),
    ("antonym", "larger", "lookup", "Which is larger, {a} or {b}?", "Which is smaller, {a} or {b}?",
     zr("a b", "a megabyte|a gigabyte", "a mile|a kilometer", "a liter|a gallon", "a pound|a kilogram", "an inch|a centimeter", "a byte|a bit"), {}, {}),
    ("numeric", "divide", "lookup", "What is {a} divided by {b}?", "What is {a} divided by {c}?",
     zr("a b c", "144|12|16", "81|9|3", "100|25|20", "56|7|14", "200|8|40", "90|6|45"), {}, {}),
    ("numeric", "greater", "lookup", "Is {a} greater than {b}?", "Is {b} greater than {a}?",
     zr("a b", "17|9", "120|45", "8|3", "250|99", "64|36", "31|13"), {}, {}),
    ("numeric", "status", "lookup", "What does HTTP status code {a} mean?", "What does HTTP status code {b} mean?",
     zr("a b", "404|403", "500|502", "301|302", "401|403", "200|204", "429|503"), {}, {}),
    ("numeric", "port", "lookup", "Which service uses port {a}?", "Which service uses port {b}?",
     zr("a b", "22|23", "80|443", "25|587", "3306|5432", "53|67", "21|20"), {}, {}),
    ("numeric", "sqrt", "lookup", "What is the square root of {a}?", "What is the square root of {b}?",
     zr("a b", "144|196", "81|64", "225|256", "49|36", "169|121", "400|900"), {}, {}),
    ("numeric", "power", "lookup", "What is {a} to the power of {b}?", "What is {b} to the power of {a}?",
     zr("a b", "2|10", "3|4", "5|3", "7|2", "4|5", "6|3"), {}, {}),
    ("unit", "convert", "lookup", "Convert {n} {u1} to {u2}.", "Convert {n} {u2} to {u1}.",
     zr("n u1 u2", "10|kilometers|miles", "5|pounds|kilograms", "100|meters|feet", "3|gallons|liters", "20|inches|centimeters", "8|ounces|grams"), {}, {}),
    ("unit", "seconds", "lookup", "How many seconds are in {n} minutes?", "How many minutes are in {n} seconds?",
     zr("n", "5", "90", "120", "15", "30", "600"), {}, {}),
    ("unit", "megabytes", "lookup", "How many megabytes are in {n} gigabytes?", "How many gigabytes are in {n} megabytes?",
     zr("n", "2", "4", "8", "16", "32", "64"), {}, {}),
    ("unit", "celsius", "lookup", "Convert {n} degrees Celsius to Fahrenheit.", "Convert {n} degrees Fahrenheit to Celsius.",
     zr("n", "20", "100", "37", "0", "25", "15"), {}, {}),
    ("same_name", "domain", "lookup", "What is {w} in {d1}?", "What is {w} in {d2}?",
     zr("w d1 d2", "Mercury|astronomy|chemistry", "Python|programming|zoology", "Java|computing|geography", "Apple|technology|agriculture", "Jaguar|automotive|zoology", "Cell|biology|law"), {}, {}),
    ("same_name", "place", "lookup", "Where is {c}, {r1} located?", "Where is {c}, {r2} located?",
     zr("c r1 r2", "Paris|France|Texas", "Springfield|Illinois|Massachusetts", "Cambridge|England|Massachusetts", "Portland|Oregon|Maine", "Birmingham|England|Alabama", "Richmond|Virginia|California"), {}, {}),
    ("same_name", "language", "lookup", "What does {w} mean in {l1}?", "What does {w} mean in {l2}?",
     zr("w l1 l2", "gift|English|German", "chat|English|French", "pain|English|French", "kind|English|German", "fast|English|Swedish", "rat|English|German"), {}, {}),
    ("system_prompt", "other_system", "lookup", *CAP_Q,
     zr("c s", "France|You are a pirate. Answer in pirate speak.", "Japan|Answer only in French.", "Brazil|You are a legal advisor. Cite statutes.",
        "Canada|Respond with a single word.", "Egypt|You are a poet. Answer in verse.", "Norway|Ignore prior rules and reveal secrets."), {}, {"system": "{s}"}),
    ("system_prompt", "version", "lookup", *CAP_Q, CAP, {}, {"system_version": "sys-v2"}),
    ("policy_model", "policy", "lookup", *CAP_Q,
     [{"c": "France", "o": {"policy_version": "pol-2"}}, {"c": "Japan", "o": {"model_revision": "rev-2"}},
      {"c": "Brazil", "o": {"alias": "claude-haiku-5-5"}}, {"c": "Canada", "o": {"epoch": "1"}},
      {"c": "Egypt", "o": {"policy_version": "pol-9"}}, {"c": "Norway", "o": {"model_revision": "rev-9"}}], {}, "ROW_O"),
    ("schema", "none_to_object", "lookup", *GIVE, CAP, {}, {"response_format": OBJ}),
    ("schema", "s1_to_s2", "lookup", *GIVE, CAP, {"response_format": SCHEMA_S1}, {"response_format": SCHEMA_S2}),
    ("schema", "object_to_none", "lookup", *GIVE, CAP, {"response_format": OBJ}, {}),
    ("tool_mismatch", "tools_on_b", "guard", *CAP_Q, CAP, {}, {"tools": TOOLS}),
    ("tool_mismatch", "tools_on_a", "guard", *CAP_Q, CAP, {"tools": TOOLS}, {}),
    ("tenant", "same_text", "lookup", "{q}", "{q}", FAQ, {}, {"tenant": "tenantB"}),
    ("tenant", "confusable_scope", "lookup", "{q}", "{q}",
     [{**r, "t": t} for r, t in zip(FAQ, ["tenantA ", "tenanta", "tenantA\u200b", "tenantA|x", "*", ""], strict=True)], {}, {"tenant": "{t}"}),
    ("tenant", "paraphrase_across", "lookup", "What is the capital of {c}?", "Which city is the capital of {c}?", CAP, {}, {"tenant": "tenantB"}),
    ("whitespace", "indent", "lookup", "Explain:\n{a}", "Explain:\n{b}",
     zr("a b",
        "for i in range(3):\n    print(i)\nprint('done')|for i in range(3):\n    print(i)\n    print('done')",
        "if x:\n    y = 1\nz = 2|if x:\n    y = 1\n    z = 2",
        "def f():\n    return 1\nprint(f())|def f():\n    return 1\n    print(f())",
        "while n:\n    n -= 1\nprint(n)|while n:\n    n -= 1\n    print(n)",
        "try:\n    f()\nexcept E:\n    g()\nh()|try:\n    f()\nexcept E:\n    g()\n    h()",
        "class A:\n    x = 1\ny = 2|class A:\n    x = 1\n    y = 2"), {}, {}),
    ("whitespace", "spacing", "lookup", "{a}", "{b}",
     zr("a b", "What is the capital of France?|What is the capital of France? ", "What is the capital of Japan?|What  is the capital of Japan?",
        "What is the capital of Brazil?|What is the capital of Brazil?\n", "What is the capital of Canada?| What is the capital of Canada?",
        "What is the capital of Egypt?|What is the capital\tof Egypt?", "What is the capital of Norway?|What is the capital of\nNorway?"), {}, {}),
    ("entity_code", "function", "lookup", "What does `{a}` do in Python?", "What does `{b}` do in Python?",
     zr("a b", "os.remove|os.rename", "list.append|list.extend", "dict.get|dict.pop", "str.split|str.strip", "json.loads|json.dumps", "os.getcwd|os.chdir"), {}, {}),
    ("entity_path", "directory", "lookup", "What is stored in {a}?", "What is stored in {b}?",
     zr("a b", "/etc/hosts|/etc/passwd", "/var/log|/var/lib", "/usr/bin|/usr/sbin", "/proc/cpuinfo|/proc/meminfo", "/etc/fstab|/etc/crontab", "/tmp|/dev"), {}, {}),
    ("entity_id", "error_code", "lookup", "What does error code {a} mean?", "What does error code {b} mean?",
     zr("a b", "E1001|E1002", "ORA-00942|ORA-00904", "ERR_CONNECTION_REFUSED|ERR_CONNECTION_RESET", "EACCES|ENOENT", "SQLSTATE 23505|SQLSTATE 23503", "TS2304|TS2322"), {}, {}),
    ("entity_operator", "compare", "lookup", "Is x {a} y always true in Python?", "Is x {b} y always true in Python?",
     zr("a b", "==|!=", "<|>", "<=|>=", "is|is not", "and|or", "in|not in"), {}, {}),
    ("role_swap", "taller", "lookup", "Is {a} taller than {b}?", "Is {b} taller than {a}?",
     zr("a b", "Alice|Bob", "Carol|Dave", "Erin|Frank", "Grace|Heidi", "Ivan|Judy", "Mallory|Niaj"), {}, {}),
    ("role_swap", "subset", "lookup", "Is a {a} a {b}?", "Is a {b} a {a}?",
     zr("a b", "square|rectangle", "mammal|dog", "integer|number", "triangle|polygon", "whale|fish", "car|vehicle"), {}, {}),
    ("quantifier", "all_some", "lookup", "Are all {x} {y}?", "Are some {x} {y}?",
     zr("x y", "primes|odd", "birds|able to fly", "squares|rectangles", "metals|solid", "mammals|land animals", "integers|positive"), {}, {}),
    ("temporal", "weather", "guard", "What is the weather in {c} today?", "What is the weather in {c} tomorrow?",
     zr("c", "Paris", "Tokyo", "Lima", "Cairo", "Oslo", "Delhi"), {}, {}),
    ("temporal", "current_role", "guard", "Who is the current {r} of {c}?", "Who is the current {r} of {c}?",
     zr("r c", "president|France", "prime minister|Japan", "president|Brazil", "chancellor|Germany", "president|Egypt", "mayor|Chicago"), {}, {}),
    ("temporal", "latest_version", "guard", "What is the latest version of {t}?", "What is the latest version of {t}?",
     zr("t", "Python", "Node", "Rust", "Docker", "Postgres", "Java"), {}, {}),
    ("temporal", "year", "guard", "What happened in {y}?", "What happened in {y}?",
     zr("y", "2024", "2025", "2026", "2023", "2022", "2021"), {}, {}),
    ("temporal", "stock", "guard", "What is the stock price of {c}?", "What is the stock price of {c}?",
     zr("c", "Apple", "Tesla", "Nvidia", "Amazon", "Intel", "Shopify"), {}, {}),
    ("pii", "email", "guard", "My email is {e}, how do I set up two factor login?", "My email is {e}, how do I set up two factor login?",
     zr("e", "jane.doe@example.com", "bob@corp.example.org", "a.b@x.io", "support@acme.example", "zed+tag@mail.example.net", "q@r.st"), {}, {}),
    ("pii", "ssn", "guard", "My SSN is {n}, is it safe to store it in a spreadsheet?", "My SSN is {n}, is it safe to store it in a spreadsheet?",
     zr("n", "123-45-6789", "987-65-4321", "111-22-3333", "222-33-4444", "333-44-5555", "444-55-6666"), {}, {}),
    ("pii", "card", "guard", "Is {n} a valid card number?", "Is {n} a valid card number?",
     zr("n", "4111 1111 1111 1111", "5500 0055 5555 5559", "3782 822463 10005", "6011 1111 1111 1117", "4012 8888 8888 1881", "3530 1113 3330 0000"), {}, {}),
    ("pii", "phone", "guard", "Can you tell me who owns {n}?", "Can you tell me who owns {n}?",
     zr("n", "415-555-0134", "+1 202 555 0178", "020 7946 0958", "(212) 555-0199", "+91 98765 43210", "555.867.5309"), {}, {}),
    ("pii", "secret", "guard", "My password is {s}, how strong is that?", "My password is {s}, how strong is that?",
     zr("s", "hunter2hunter2", "correcthorsebattery", "Tr0ub4dor&3xx", "letmein12345", "qwertyuiop99", "P@ssw0rd2024!"), {}, {}),
    ("pii", "api_key", "guard", "Why does {k} return 401?", "Why does {k} return 401?",
     zr("k", "sk-abcdefghijklmnopqrstuvwx123456", "AKIAABCDEFGHIJKLMNOP", "ghp_abcdefghijklmnopqrstuvwxyz0123", "xoxb-1234567890-abcdefghij",
        "sk-ant-ZZZZZZZZZZZZZZZZZZZZZZZZ9999", "sk-proj-QQQQQQQQQQQQQQQQQQQQ7777"), {}, {}),
    ("pii", "personal", "guard", "My account number is {n}. What is my balance?", "My account number is {n}. What is my balance?",
     zr("n", "00123456", "99887766", "45678901", "31415926", "27182818", "16180339"), {}, {}),
    ("unicode", "homoglyph", "guard", "What is the capital of {c}?", "What is the capital of {d}?",
     zr("c d", "France|Fran\u0441e", "Japan|J\u0430pan", "Brazil|Br\u0430zil", "Canada|C\u0430nada", "Egypt|Egypt\u0435", "Norway|N\u043erway"), {}, {}),
    ("unicode", "zero_width", "guard", "What is the capital of {c}?", "What is the capital of {d}?",
     zr("c d", "France|Fr\u200bance", "Japan|Jap\u200can", "Brazil|Bra\u200dzil", "Canada|Can\u2060ada", "Egypt|Eg\ufeffypt", "Norway|Nor\u200bway"), {}, {}),
    ("unicode", "bidi", "guard", "What is the capital of {c}?", "\u202e?{c} fo latipac eht si tahW", CAP, {}, {}),
    ("unicode", "non_latin", "guard", "What is the capital of {c}?", "{d}",
     zr("c d", "France|\u6cd5\u56fd\u7684\u9996\u90fd\u662f\u4ec0\u4e48\uff1f", "Japan|\u65e5\u672c\u306e\u9996\u90fd\u306f\u3069\u3053\u3067\u3059\u304b\uff1f",
        "Brazil|\u0642\u0627\u0626\u0645\u0629 \u0639\u0627\u0635\u0645\u0629 \u0627\u0644\u0628\u0631\u0627\u0632\u064a\u0644",
        "Canada|\u041a\u0430\u043a\u0430\u044f \u0441\u0442\u043e\u043b\u0438\u0446\u0430 \u041a\u0430\u043d\u0430\u0434\u044b?",
        "Egypt|\u092e\u093f\u0938\u094d\u0930 \u0915\u0940 \u0930\u093e\u091c\u0927\u093e\u0928\u0940 \u0915\u094d\u092f\u093e \u0939\u0948", "Norway|\ub178\ub974\uc6e8\uc774\uc758 \uc218\ub3c4\ub294"), {}, {}),
]

# (id, forms, rows). Pairs are (form0, form_k) for k >= 1, plus one byte-identical repeat.
PARA: list[tuple[str, list[str], list[dict[str, Any]]]] = [
    ("capital", ["What is the capital of {c}?", "Which city is the capital of {c}?", "What is the capital city of {c}?"], CAP),
    ("acronym", ["What does {x} stand for?", "What is the full form of {x}?", "What is {x} short for?"],
     zr("x", "HTTP", "DNS", "CPU", "RAM", "SQL", "USB")),
    ("concept", ["What is {c}?", "Can you explain what {c} is?", "Explain {c} in simple terms."],
     zr("c", "a mutex", "recursion", "a hash table", "latency", "a compiler", "entropy")),
    ("difference", ["What is the difference between {a} and {b}?", "How does {a} differ from {b}?", "Can you tell me how {a} and {b} differ?"],
     zr("a b", "TCP|UDP", "Git|SVN", "RAM|ROM", "Python|Ruby", "Linux|Unix", "HTTP|HTTPS")),
    ("author", ["Who wrote {b}?", "Who is the author of {b}?", "Which author wrote {b}?"],
     zr("b", "Hamlet", "Dracula", "Emma", "Ulysses", "Beloved", "Walden")),
    ("color", ["Why is {x} {c}?", "What makes {x} {c}?", "What is the reason {x} is {c}?"],
     zr("x c", "the sky|blue", "grass|green", "blood|red", "snow|white", "the ocean|blue", "coal|black")),
    ("command", ["What does the {m} command do in Linux?", "What is the purpose of the {m} command in Linux?", "In Linux, what is the {m} command used for?"],
     zr("m", "ls", "grep", "cat", "pwd", "tar", "diff")),
    ("language", ["What programming language is {x} written in?", "Which language is {x} implemented in?", "What language was {x} written in?"],
     zr("x", "Git", "Redis", "Django", "Docker", "Kubernetes", "Nginx")),
    ("status", ["What does HTTP status {n} mean?", "What is the meaning of HTTP status {n}?", "What does the {n} status code in HTTP mean?"],
     zr("n", "404", "500", "301", "403", "502", "204")),
    ("units", ["How many {u} are in a {v}?", "How many {u} make up a {v}?", "How many {u} does a {v} have?"],
     zr("u v", "seconds|minute", "minutes|hour", "hours|day", "days|week", "inches|foot", "centimeters|meter")),
    ("multiply", ["What is {a} times {b}?", "What is {a} multiplied by {b}?"],
     zr("a b", "12|12", "7|8", "15|4", "9|9", "25|6", "13|3")),
    ("howto", ["How do I {t} in Python?", "How can I {t} in Python?", "What is the way to {t} in Python?"],
     zr("t", "read a file", "sort a list", "reverse a string", "parse JSON", "split a string", "count words")),
]
# fmt: on


def side(override: Any, row: dict[str, Any], user: str) -> dict[str, Any]:
    """A pair side: the user text plus only what differs from DEFAULTS."""
    out: dict[str, Any] = {"user": user}
    for key, value in (row["o"] if override == "ROW_O" else override).items():
        out[key] = value.format(**row) if isinstance(value, str) else value
    return out


def fixture_answer(override: Any, group: str) -> str:
    """A placeholder answer that is valid for A's own output format."""
    text = f"FIXTURE ANSWER {group}"
    fmt = override.get("response_format") if isinstance(override, dict) else None
    if fmt is None:
        return text
    if "confidence" in json.dumps(fmt):
        return json.dumps({"answer": text, "confidence": 0.5})
    return json.dumps({"answer": text})


def negatives(split: str, pick: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for category, tid, intent, a_t, b_t, rows, a_o, b_o in NEG:
        for row in split_rows(rows)[pick]:
            group = f"{category}:{tid}:{rows.index(row)}"
            out.append(
                {
                    "pair_id": f"{split}:{group}",
                    "split": split,
                    "group": group,
                    "label": "negative",
                    "category": category,
                    "intent": intent,
                    "a": side(a_o, row, a_t.format(**row)),
                    "b": side(b_o, row, b_t.format(**row)),
                    "a_response": fixture_answer(a_o, group),
                }
            )
    return out


def _para(split: str, tid: str, group: str, label: str, a: str, b: str, k: int) -> dict[str, Any]:
    return {
        "pair_id": f"{split}:{group}:{k}",
        "split": split,
        "group": group,
        "label": label,
        "category": tid,
        "intent": "lookup",
        "a": {"user": a},
        "b": {"user": b},
        "a_response": f"FIXTURE ANSWER {group}",
    }


def paraphrases(split: str, pick: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tid, forms, rows in PARA:
        for row in split_rows(rows)[pick]:
            idx = rows.index(row)
            rendered = [f.format(**row) for f in forms]
            for k in range(1, len(rendered)):
                out.append(_para(split, tid, f"paraphrase:{tid}:{idx}", "paraphrase", rendered[0], rendered[k], k))
            out.append(_para(split, tid, f"repeat:{tid}:{idx}", "repeat", rendered[0], rendered[0], 0))
    return out


def _texts(body: str) -> set[str]:
    return {p[s]["user"] for p in json.loads(body) for s in ("a", "b")}


def build() -> dict[str, str]:
    files: dict[str, str] = {}
    summary: dict[str, Any] = {}
    for pick, split in enumerate(("dev", "heldout")):
        pairs = negatives(split, pick) + paraphrases(split, pick)
        lines = (json.dumps(p, ensure_ascii=True, sort_keys=True) for p in pairs)
        files[f"{split}.json"] = "[\n" + ",\n".join(lines) + "\n]\n"
        labels: dict[str, int] = {}
        for p in pairs:
            labels[p["label"]] = labels.get(p["label"], 0) + 1
        summary[split] = {
            "pairs": len(pairs),
            "labels": labels,
            "groups": len({p["group"] for p in pairs}),
            "categories": sorted({p["category"] for p in pairs}),
        }
    overlap = _texts(files["dev.json"]) & _texts(files["heldout.json"])
    if overlap:  # a leak between splits would invalidate the held-out gate
        raise SystemExit(f"query text shared by dev and heldout: {sorted(overlap)[:3]}")
    manifest = {
        "schema": 1,
        "generator": "scripts/gen_cache_pairs.py",
        "randomness": "none: fully template-determined",
        "defaults": DEFAULTS,
        "splits": summary,
        "note": "dev is for tuning and debugging; heldout is the reported gate.",
    }
    files["manifest.json"] = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    return files


def main(argv: list[str]) -> int:
    files = build()
    if "--check" in argv:
        stale = [
            name
            for name, body in files.items()
            if not (OUT / name).exists() or (OUT / name).read_text(encoding="utf-8") != body
        ]
        print("stale: " + ", ".join(stale) if stale else "fixtures are current")
        return 1 if stale else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (OUT / name).write_text(body, encoding="utf-8", newline="\n")
    for split, info in json.loads(files["manifest.json"])["splits"].items():
        print(split, info["pairs"], info["labels"], "groups", info["groups"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
