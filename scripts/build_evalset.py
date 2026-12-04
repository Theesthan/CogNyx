"""Build the frozen held-out evaluation set: data/evalset/evalset.jsonl.

120 items, 30 each of QA, code, math and structured JSON (PRD section 6, reduced from
200 per docs/PLAN-2DAY.md section 4 and labeled as reduced).

Provenance: every item is authored in this repository, so the licence is clean and no
third-party terms restrict publishing the outputs. The cost of that choice is honest and
recorded in docs/DATA_NOTES.md: these are authored and templated prompts, not a sample of
a production workload, so they measure the pair's behaviour on these tasks and nothing
more. Items carry a `group` so a grouped split cannot leak a near-duplicate between
train, calibration and test.

Run: python scripts/build_evalset.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "evalset" / "evalset.jsonl"

SOURCE = "authored-in-repo"
LICENSE = "CC0-1.0 (authored for this repository)"

Item = dict[str, Any]


def item(
    ident: str,
    task: str,
    group: str,
    prompt: str,
    check: dict[str, Any],
    max_output_tokens: int,
    system: str | None = None,
) -> Item:
    messages = [{"role": "user", "content": prompt}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return {
        "id": ident,
        "task": task,
        "group": group,
        "source": SOURCE,
        "license": LICENSE,
        "messages": messages,
        "check": check,
        "max_output_tokens": max_output_tokens,
    }


# --- math and logic ----------------------------------------------------------

MUL = [(31, 17), (48, 23), (127, 6), (19, 44), (203, 12), (87, 33)]
PCT = [(15, 240), (35, 180), (8, 925), (62, 450), (120, 85)]
RATE = [(360, 4), (255, 3), (140, 8), (612, 6), (90, 5)]
TOGETHER = [(36, 2), (45, 4), (60, 3), (84, 6), (28, 3)]
SEQ = [(4, 7), (11, -3), (100, 25), (2, 13), (-9, 5)]
UNITS = [
    ("How many grams are in 3.5 kilograms?", 3500, 0),
    ("How many centimetres are in 2.4 metres?", 240, 0),
    ("How many minutes are in 4.25 hours?", 255, 0),
    ("How many millilitres are in 1.75 litres?", 1750, 0),
]

MATH_SYSTEM = "Solve the problem. End your reply with the final numeric answer."


def math_items() -> list[Item]:
    out: list[Item] = []
    for i, (a, b) in enumerate(MUL, 1):
        out.append(
            item(
                f"math-mul-{i:02d}", "math", "math/arith-mul",
                f"What is {a} * {b}?",
                {"kind": "numeric", "expected": a * b, "tolerance": 0}, 128, MATH_SYSTEM,
            )
        )
    for i, (p, n) in enumerate(PCT, 1):
        out.append(
            item(
                f"math-pct-{i:02d}", "math", "math/percent",
                f"What is {p}% of {n}?",
                {"kind": "numeric", "expected": p * n / 100, "tolerance": 0.01}, 128, MATH_SYSTEM,
            )
        )
    for i, (d, h) in enumerate(RATE, 1):
        out.append(
            item(
                f"math-rate-{i:02d}", "math", "math/word-rate",
                f"A train covers {d} km in {h} hours. What is its average speed in km/h?",
                {"kind": "numeric", "expected": d / h, "tolerance": 0.01}, 128, MATH_SYSTEM,
            )
        )
    for i, (total, ratio) in enumerate(TOGETHER, 1):
        younger = total / (ratio + 1)
        out.append(
            item(
                f"math-ages-{i:02d}", "math", "math/word-ratio",
                f"Ana is {ratio} times as old as Ben. Their ages add up to {total}. "
                "How old is Ben?",
                {"kind": "numeric", "expected": younger, "tolerance": 0.01}, 128, MATH_SYSTEM,
            )
        )
    for i, (start, step) in enumerate(SEQ, 1):
        terms = [start + step * k for k in range(4)]
        shown = ", ".join(str(t) for t in terms)
        out.append(
            item(
                f"math-seq-{i:02d}", "math", "math/sequence",
                f"The sequence continues with a constant difference: {shown}. "
                "What is the next number?",
                {"kind": "numeric", "expected": start + step * 4, "tolerance": 0}, 128,
                MATH_SYSTEM,
            )
        )
    for i, (prompt, expected, tol) in enumerate(UNITS, 1):
        out.append(
            item(
                f"math-unit-{i:02d}", "math", "math/unit-convert", prompt,
                {"kind": "numeric", "expected": expected, "tolerance": tol}, 128, MATH_SYSTEM,
            )
        )
    return out


# --- short-answer QA ---------------------------------------------------------

QA_SYSTEM = "Answer with the shortest correct answer and nothing else."

QA: list[tuple[str, str, str, list[str]]] = [
    ("qa/chem-symbol", "What is the chemical symbol for gold?", "Au", []),
    ("qa/chem-symbol", "What is the chemical symbol for iron?", "Fe", []),
    ("qa/chem-symbol", "What is the chemical symbol for potassium?", "K", []),
    ("qa/chem-symbol", "What is the chemical symbol for sodium?", "Na", []),
    ("qa/chem-symbol", "What is the chemical symbol for tungsten?", "W", []),
    ("qa/capitals", "What is the capital of Australia?", "Canberra", []),
    ("qa/capitals", "What is the capital of Brazil?", "Brasilia", ["Brasilia"]),
    ("qa/capitals", "What is the capital of Canada?", "Ottawa", []),
    ("qa/capitals", "What is the capital of Switzerland?", "Bern", ["Berne"]),
    ("qa/capitals", "What is the capital of Turkey?", "Ankara", []),
    ("qa/si-units", "What is the SI unit of force?", "newton", ["newtons", "N"]),
    ("qa/si-units", "What is the SI unit of pressure?", "pascal", ["pascals", "Pa"]),
    ("qa/si-units", "What is the SI unit of frequency?", "hertz", ["Hz"]),
    ("qa/si-units", "What is the SI unit of electrical resistance?", "ohm", ["ohms"]),
    ("qa/si-units", "What is the SI unit of power?", "watt", ["watts", "W"]),
    ("qa/planets", "Which planet is known as the Red Planet?", "Mars", []),
    ("qa/planets", "Which planet is closest to the Sun?", "Mercury", []),
    ("qa/planets", "Which is the largest planet in the Solar System?", "Jupiter", []),
    ("qa/planets", "Which planet is best known for its prominent ring system?", "Saturn", []),
    ("qa/planets", "Which planet is seventh in order from the Sun?", "Uranus", []),
    ("qa/computing", "Which HTTP status code means Not Found?", "404", []),
    ("qa/computing", "What is the base of the hexadecimal number system?", "16", ["sixteen"]),
    ("qa/computing", "What does SQL stand for?", "Structured Query Language", []),
    (
        "qa/computing",
        "Which basic data structure serves elements first in, first out?",
        "queue",
        ["a queue"],
    ),
    (
        "qa/computing",
        "In Big O notation, what is the worst-case time complexity of binary search "
        "on a sorted array?",
        "O(log n)",
        ["log n", "O(logn)"],
    ),
    ("qa/general", "Which is the largest ocean on Earth?", "Pacific", ["Pacific Ocean"]),
    ("qa/general", "What is the chemical formula for water?", "H2O", []),
    (
        "qa/general",
        "At what temperature in degrees Celsius does water freeze at standard pressure?",
        "0",
        ["zero"],
    ),
    ("qa/general", "How many sides does a hexagon have?", "6", ["six"]),
    ("qa/general", "How many continents are there by the conventional seven-continent model?",
     "7", ["seven"]),
]


def qa_items() -> list[Item]:
    out: list[Item] = []
    counters: dict[str, int] = {}
    for group, prompt, expected, also in QA:
        counters[group] = counters.get(group, 0) + 1
        slug = group.split("/")[1]
        out.append(
            item(
                f"qa-{slug}-{counters[group]:02d}", "qa", group, prompt,
                {
                    "kind": "exact_match",
                    "expected": expected,
                    "also_accept": also,
                    "normalize": ["lower", "strip", "punct", "collapse_ws", "fold_accents"],
                },
                64, QA_SYSTEM,
            )
        )
    return out


# --- code --------------------------------------------------------------------

CODE_SYSTEM = (
    "Write the requested Python function. Output only the function definition, "
    "no explanation and no example usage."
)

CODE: list[tuple[str, str, str, list[list[Any]]]] = [
    ("code/strings", "reverse_string", "reverse_string(s) returning s reversed",
     [[["abc"], "cba"], [[""], ""], [["racecar"], "racecar"]]),
    ("code/strings", "count_vowels",
     "count_vowels(s) returning how many of a, e, i, o, u appear in s, case insensitive",
     [[["hello"], 2], [["XYZ"], 0], [["AEiou"], 5]]),
    ("code/strings", "is_palindrome",
     "is_palindrome(s) returning True if s reads the same backwards, comparing only "
     "lowercase letters and digits and ignoring everything else",
     [[["A man, a plan, a canal: Panama"], True], [["hello"], False], [[""], True]]),
    ("code/strings", "capitalize_words",
     "capitalize_words(s) returning s with the first letter of each whitespace separated "
     "word uppercased and the rest of each word left unchanged",
     [[["hello world"], "Hello World"], [["a"], "A"], [[""], ""]]),
    ("code/strings", "dedupe_chars",
     "dedupe_chars(s) returning s with later duplicate characters removed, keeping first "
     "appearance order",
     [[["aabbcc"], "abc"], [["abcabc"], "abc"], [[""], ""]]),
    ("code/lists", "sum_even", "sum_even(nums) returning the sum of the even numbers in nums",
     [[[[1, 2, 3, 4]], 6], [[[]], 0], [[[1, 3, 5]], 0]]),
    ("code/lists", "max_difference",
     "max_difference(nums) returning the largest value minus the smallest, or 0 if nums "
     "has fewer than two elements",
     [[[[3, 9, 1]], 8], [[[5]], 0], [[[]], 0]]),
    ("code/lists", "flatten_once",
     "flatten_once(items) returning a list with any inner lists expanded one level, "
     "leaving non-list elements in place",
     [[[[1, [2, 3], 4]], [1, 2, 3, 4]], [[[]], []], [[[[1], [2]]], [1, 2]]]),
    ("code/lists", "chunk",
     "chunk(items, size) splitting items into consecutive lists of length size, with a "
     "shorter final chunk if needed",
     [[[[1, 2, 3, 4, 5], 2], [[1, 2], [3, 4], [5]]], [[[], 3], []],
      [[[1, 2, 3], 3], [[1, 2, 3]]]]),
    ("code/lists", "rotate_left",
     "rotate_left(items, k) returning items rotated k places to the left, where k may "
     "exceed the length",
     [[[[1, 2, 3, 4], 1], [2, 3, 4, 1]], [[[1, 2, 3], 5], [3, 1, 2]], [[[], 2], []]]),
    ("code/mathfn", "factorial",
     "factorial(n) returning n factorial for n greater than or equal to 0",
     [[[0], 1], [[5], 120], [[1], 1]]),
    ("code/mathfn", "fib",
     "fib(n) returning the nth Fibonacci number with fib(0) == 0 and fib(1) == 1",
     [[[0], 0], [[1], 1], [[10], 55]]),
    ("code/mathfn", "gcd",
     "gcd(a, b) returning the greatest common divisor of two positive integers",
     [[[12, 18], 6], [[7, 13], 1], [[100, 75], 25]]),
    ("code/mathfn", "is_prime",
     "is_prime(n) returning True if n is a prime number and False otherwise, including "
     "for n below 2",
     [[[2], True], [[1], False], [[91], False]]),
    ("code/mathfn", "digit_sum",
     "digit_sum(n) returning the sum of the decimal digits of a non-negative integer",
     [[[0], 0], [[9875], 29], [[10], 1]]),
    ("code/dicts", "invert_dict",
     "invert_dict(d) returning a new dict mapping each value back to its key",
     [[[{"a": 1}], {"1": "a"}], [[{}], {}], [[{"x": "y"}], {"y": "x"}]]),
    ("code/dicts", "merge_sum",
     "merge_sum(a, b) returning a dict whose values are the sums of matching keys, "
     "keeping keys present in only one input",
     [[[{"x": 1}, {"x": 2}], {"x": 3}], [[{}, {"y": 5}], {"y": 5}], [[{}, {}], {}]]),
    ("code/dicts", "top_key",
     "top_key(d) returning the key with the largest value, or None if d is empty; on a "
     "tie return the key that compares smallest",
     [[[{"a": 3, "b": 1}], "a"], [[{}], None], [[{"a": 2, "b": 2}], "a"]]),
    ("code/dicts", "group_by_length",
     "group_by_length(words) returning a dict mapping each word length to the list of "
     "words of that length, in input order",
     [[[["a", "bb", "cc"]], {"1": ["a"], "2": ["bb", "cc"]}], [[[]], {}],
      [[["xyz"]], {"3": ["xyz"]}]]),
    ("code/dicts", "count_chars",
     "count_chars(s) returning a dict of character to how many times it appears in s",
     [[["aab"], {"a": 2, "b": 1}], [[""], {}], [["z"], {"z": 1}]]),
    ("code/recursion", "nest_depth",
     "nest_depth(x) returning the maximum nesting depth of a list, where a non-list is "
     "depth 0 and a flat list is depth 1",
     [[[[1, [2, [3]]]], 3], [[[]], 1], [[5], 0]]),
    ("code/recursion", "sum_nested",
     "sum_nested(x) returning the sum of every number inside an arbitrarily nested list",
     [[[[1, [2, [3]]]], 6], [[[]], 0], [[[[[4]]]], 4]]),
    ("code/recursion", "power",
     "power(base, exp) returning base raised to a non-negative integer exp, without "
     "using the ** operator or pow",
     [[[2, 10], 1024], [[5, 0], 1], [[3, 3], 27]]),
    ("code/recursion", "count_down",
     "count_down(n) returning the list of integers from n down to 1, or an empty list "
     "if n is below 1",
     [[[3], [3, 2, 1]], [[0], []], [[1], [1]]]),
    ("code/recursion", "binary_to_int",
     "binary_to_int(s) returning the integer value of a string of binary digits",
     [[["1011"], 11], [["0"], 0], [["1"], 1]]),
    ("code/edge", "safe_divide",
     "safe_divide(a, b) returning a divided by b, or None when b is 0",
     [[[6, 3], 2], [[1, 0], None], [[0, 5], 0]]),
    ("code/edge", "clamp",
     "clamp(value, low, high) returning value limited to the inclusive range low to high",
     [[[5, 1, 10], 5], [[-3, 0, 10], 0], [[99, 0, 10], 10]]),
    ("code/edge", "first_or_default",
     "first_or_default(items, default) returning the first element of items, or default "
     "when items is empty",
     [[[[7, 8], 0], 7], [[[], -1], -1], [[[None], 5], None]]),
    ("code/edge", "dedupe_sorted",
     "dedupe_sorted(nums) returning a sorted list of the distinct values in nums",
     [[[[3, 1, 3]], [1, 3]], [[[]], []], [[[2, 2, 2]], [2]]]),
    ("code/edge", "index_of",
     "index_of(items, target) returning the first index of target in items, or -1 when "
     "target is absent",
     [[[[1, 2, 3], 2], 1], [[[], 9], -1], [[[4], 4], 0]]),
]


def code_items() -> list[Item]:
    out: list[Item] = []
    for group, entry, spec, tests in CODE:
        out.append(
            item(
                f"code-{entry.replace('_', '-')}", "code", group,
                f"Write a Python function {spec}.",
                {"kind": "unit_test", "entry_point": entry, "tests": tests, "timeout_s": 10},
                512, CODE_SYSTEM,
            )
        )
    return out


# --- structured JSON ---------------------------------------------------------

JSON_SYSTEM = "Extract the requested fields. Reply with a single JSON object and nothing else."

STR = {"type": "string"}
INT = {"type": "integer"}
NUM = {"type": "number"}
BOOL = {"type": "boolean"}


def schema(**props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "required": list(props), "properties": dict(props)}


JSON_CASES: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]] = [
    ("json/person", "p1",
     "Ada Lovelace is 36 years old and lives in London. Extract name, age and city.",
     schema(name=STR, age=INT, city=STR),
     {"name": "Ada Lovelace", "age": 36, "city": "London"}),
    ("json/person", "p2",
     "Grace Hopper, aged 45, is based in Arlington. Extract name, age and city.",
     schema(name=STR, age=INT, city=STR),
     {"name": "Grace Hopper", "age": 45, "city": "Arlington"}),
    ("json/person", "p3",
     "Alan Turing is 41 and works in Manchester. Extract name, age and city.",
     schema(name=STR, age=INT, city=STR),
     {"name": "Alan Turing", "age": 41, "city": "Manchester"}),
    ("json/person", "p4",
     "Katherine Johnson, 52, lives in Hampton. Extract name, age and city.",
     schema(name=STR, age=INT, city=STR),
     {"name": "Katherine Johnson", "age": 52, "city": "Hampton"}),
    ("json/person", "p5",
     "Tim Berners-Lee is 39 years old, residing in Geneva. Extract name, age and city.",
     schema(name=STR, age=INT, city=STR),
     {"name": "Tim Berners-Lee", "age": 39, "city": "Geneva"}),
    ("json/order", "o1",
     "Order 7781: 3 units of widget at 12.50 each, shipped. Extract order_id, quantity, "
     "unit_price and shipped.",
     schema(order_id=STR, quantity=INT, unit_price=NUM, shipped=BOOL),
     {"order_id": "7781", "quantity": 3, "unit_price": 12.5, "shipped": True}),
    ("json/order", "o2",
     "Order 1042: 10 units of bolt at 0.75 each, not yet shipped. Extract order_id, "
     "quantity, unit_price and shipped.",
     schema(order_id=STR, quantity=INT, unit_price=NUM, shipped=BOOL),
     {"order_id": "1042", "quantity": 10, "unit_price": 0.75, "shipped": False}),
    ("json/order", "o3",
     "Order 55: 1 unit of monitor at 249.0, shipped. Extract order_id, quantity, "
     "unit_price and shipped.",
     schema(order_id=STR, quantity=INT, unit_price=NUM, shipped=BOOL),
     {"order_id": "55", "quantity": 1, "unit_price": 249.0, "shipped": True}),
    ("json/order", "o4",
     "Order 9003: 24 units of cable at 3.20 each, awaiting dispatch. Extract order_id, "
     "quantity, unit_price and shipped.",
     schema(order_id=STR, quantity=INT, unit_price=NUM, shipped=BOOL),
     {"order_id": "9003", "quantity": 24, "unit_price": 3.2, "shipped": False}),
    ("json/order", "o5",
     "Order 318: 6 units of keyboard at 45.99 each, already shipped. Extract order_id, "
     "quantity, unit_price and shipped.",
     schema(order_id=STR, quantity=INT, unit_price=NUM, shipped=BOOL),
     {"order_id": "318", "quantity": 6, "unit_price": 45.99, "shipped": True}),
    ("json/event", "e1",
     "The standup runs on 2026-03-04 at 09:30 in Room B. Extract title, date, time and room.",
     schema(title=STR, date=STR, time=STR, room=STR),
     {"title": "standup", "date": "2026-03-04", "time": "09:30", "room": "Room B"}),
    ("json/event", "e2",
     "The retro runs on 2026-07-19 at 16:00 in Room 4. Extract title, date, time and room.",
     schema(title=STR, date=STR, time=STR, room=STR),
     {"title": "retro", "date": "2026-07-19", "time": "16:00", "room": "Room 4"}),
    ("json/event", "e3",
     "The demo runs on 2026-11-02 at 14:15 in the Atrium. Extract title, date, time and room.",
     schema(title=STR, date=STR, time=STR, room=STR),
     {"title": "demo", "date": "2026-11-02", "time": "14:15", "room": "Atrium"}),
    ("json/event", "e4",
     "The review runs on 2026-01-23 at 11:45 in Room C. Extract title, date, time and room.",
     schema(title=STR, date=STR, time=STR, room=STR),
     {"title": "review", "date": "2026-01-23", "time": "11:45", "room": "Room C"}),
    ("json/event", "e5",
     "The kickoff runs on 2026-09-08 at 08:00 in the Annex. Extract title, date, time and room.",
     schema(title=STR, date=STR, time=STR, room=STR),
     {"title": "kickoff", "date": "2026-09-08", "time": "08:00", "room": "Annex"}),
    ("json/config", "c1",
     "Service api listens on port 8080 with debug off and 4 workers. Extract service, "
     "port, debug and workers.",
     schema(service=STR, port=INT, debug=BOOL, workers=INT),
     {"service": "api", "port": 8080, "debug": False, "workers": 4}),
    ("json/config", "c2",
     "Service worker listens on port 9000 with debug on and 2 workers. Extract service, "
     "port, debug and workers.",
     schema(service=STR, port=INT, debug=BOOL, workers=INT),
     {"service": "worker", "port": 9000, "debug": True, "workers": 2}),
    ("json/config", "c3",
     "Service gateway listens on port 443 with debug off and 16 workers. Extract service, "
     "port, debug and workers.",
     schema(service=STR, port=INT, debug=BOOL, workers=INT),
     {"service": "gateway", "port": 443, "debug": False, "workers": 16}),
    ("json/config", "c4",
     "Service cache listens on port 6379 with debug off and 1 worker. Extract service, "
     "port, debug and workers.",
     schema(service=STR, port=INT, debug=BOOL, workers=INT),
     {"service": "cache", "port": 6379, "debug": False, "workers": 1}),
    ("json/config", "c5",
     "Service search listens on port 9200 with debug on and 8 workers. Extract service, "
     "port, debug and workers.",
     schema(service=STR, port=INT, debug=BOOL, workers=INT),
     {"service": "search", "port": 9200, "debug": True, "workers": 8}),
    ("json/measure", "m1",
     "Sensor A read 23.4 degrees Celsius at 61 percent humidity. Extract sensor, "
     "temperature_c and humidity_pct.",
     schema(sensor=STR, temperature_c=NUM, humidity_pct=INT),
     {"sensor": "A", "temperature_c": 23.4, "humidity_pct": 61}),
    ("json/measure", "m2",
     "Sensor B read -4.0 degrees Celsius at 88 percent humidity. Extract sensor, "
     "temperature_c and humidity_pct.",
     schema(sensor=STR, temperature_c=NUM, humidity_pct=INT),
     {"sensor": "B", "temperature_c": -4.0, "humidity_pct": 88}),
    ("json/measure", "m3",
     "Sensor C read 100.5 degrees Celsius at 5 percent humidity. Extract sensor, "
     "temperature_c and humidity_pct.",
     schema(sensor=STR, temperature_c=NUM, humidity_pct=INT),
     {"sensor": "C", "temperature_c": 100.5, "humidity_pct": 5}),
    ("json/measure", "m4",
     "Sensor D read 0.0 degrees Celsius at 42 percent humidity. Extract sensor, "
     "temperature_c and humidity_pct.",
     schema(sensor=STR, temperature_c=NUM, humidity_pct=INT),
     {"sensor": "D", "temperature_c": 0.0, "humidity_pct": 42}),
    ("json/measure", "m5",
     "Sensor E read 37.2 degrees Celsius at 70 percent humidity. Extract sensor, "
     "temperature_c and humidity_pct.",
     schema(sensor=STR, temperature_c=NUM, humidity_pct=INT),
     {"sensor": "E", "temperature_c": 37.2, "humidity_pct": 70}),
    ("json/contact", "k1",
     "Reach Dana Mir at dana@example.com or on extension 412. Extract name, email "
     "and extension.",
     schema(name=STR, email=STR, extension=INT),
     {"name": "Dana Mir", "email": "dana@example.com", "extension": 412}),
    ("json/contact", "k2",
     "Reach Omar Vega at omar@example.org or on extension 77. Extract name, email "
     "and extension.",
     schema(name=STR, email=STR, extension=INT),
     {"name": "Omar Vega", "email": "omar@example.org", "extension": 77}),
    ("json/contact", "k3",
     "Reach Lin Cho at lin@example.net or on extension 1203. Extract name, email "
     "and extension.",
     schema(name=STR, email=STR, extension=INT),
     {"name": "Lin Cho", "email": "lin@example.net", "extension": 1203}),
    ("json/contact", "k4",
     "Reach Priya Rao at priya@example.com or on extension 8. Extract name, email "
     "and extension.",
     schema(name=STR, email=STR, extension=INT),
     {"name": "Priya Rao", "email": "priya@example.com", "extension": 8}),
    ("json/contact", "k5",
     "Reach Sam Osei at sam@example.co or on extension 560. Extract name, email "
     "and extension.",
     schema(name=STR, email=STR, extension=INT),
     {"name": "Sam Osei", "email": "sam@example.co", "extension": 560}),
]


def json_items() -> list[Item]:
    out: list[Item] = []
    for group, slug, prompt, json_schema, expected in JSON_CASES:
        out.append(
            item(
                f"json-{slug}", "json", group, prompt,
                {"kind": "json_schema", "schema": json_schema, "expected_fields": expected},
                256, JSON_SYSTEM,
            )
        )
    return out


def build() -> list[Item]:
    items = math_items() + qa_items() + code_items() + json_items()
    for task in ("math", "qa", "code", "json"):
        count = sum(1 for i in items if i["task"] == task)
        if count != 30:
            msg = f"{task} produced {count} items, expected 30"
            raise RuntimeError(msg)
    return items


def main() -> None:
    items = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        for entry in items:
            fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
    groups = {str(i["group"]) for i in items}
    print(f"wrote {len(items)} items in {len(groups)} groups to {OUT}")
    for task in ("qa", "code", "math", "json"):
        task_groups = {str(i["group"]) for i in items if i["task"] == task}
        print(f"  {task:5s} 30 items, {len(task_groups)} groups")


if __name__ == "__main__":
    main()
