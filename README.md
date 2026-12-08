# CogNyx

An OpenAI-compatible inference gateway that serves the cheapest model which provably passes, and
prices every decision honestly.

Every number below was measured by this build. Three of the nine release gates are published
FAILs. A measured FAIL published as a FAIL is the point of the project; a fabricated PASS would
be the only unrecoverable failure.

## How it works

Every request rides one of four lines, and the dashboard draws them as a route map.

1. **Cache.** With the cache on (`COGNYX_CACHE`), an exact match on the tenant's own earlier
   request is served straight back. Nothing crosses tenants, ever.
2. **Draft.** Otherwise a small model (haiku) writes a draft. The draft is held back, not
   streamed, while hard validators (JSON Schema, required fields, length, syntax) and a judge
   check it.
3. **Accept or escalate.** A draft that passes is served. A draft that fails is thrown away and
   the strong model (sonnet) answers instead. The thrown-away draft is still billed, and the
   ledger says so.
4. **Direct.** A task that no validator can check never gets a draft. It goes straight to the
   strong model.

Every attempt lands in an append-only ledger with its tokens and two cost columns: provider
spend as metered, and modeled cost from published prices. The two are never added together. If
nothing valid comes back, the client gets a typed error, never a guess.

## Who uses it, and how

- **An app team** points its existing OpenAI SDK at the gateway: change `base_url`, use a
  CogNyx key, keep the code (the chat completions subset, streaming included). Their requests now get cached, drafted, checked and escalated
  without them choosing a model per call.
- **An operator** opens `/dashboard`, pastes an operator key, and reads the Live view: the
  route map of the tenant's traffic, the four answers (is it saving money, where requests went,
  what is failing, why one request went there), recent requests with each one's route, and the
  two-column cost report. An admin key also sees the prompt-cache diagnosis.
- **An evaluator** opens the same page with no key. The Results view shows the measured runs,
  workload by workload, with every gate verdict, FAILs included, and the commit and manifest
  they came from.

## What actually ships

| Layer | State in this build |
|---|---|
| **Exact cache** | Keyed on a SHA-256 over tenant scope plus the full canonical request. On the request path, off by default (`COGNYX_CACHE=exact\|semantic`). |
| **Guarded semantic cache** | Real pinned ONNX MiniLM embeddings, entity checks, and bidirectional NLI entailment on every candidate above the retrieval threshold. No high-cosine bypass. Opt-in per tenant and per task. |
| **Router** | **A fixed small route with a verifiability guard, not a learned one.** No trained router exists: the pilot produced 21 of 22 positive labels, too little variance to fit anything. The 18 features, LightGBM path and calibration are implemented and benchmarked, but the shipped decision is deterministic, and the benchmark that produced G6 ran on synthetic weights. |
| **Verified cascade** | On the request path. A draft is buffered in full, checked by hard validators and the judge, then accepted or escalated. A rejected draft is discarded, never served. A task no validator can check is never drafted at all. |
| **Cost ledger** | Append-only, one row per attempt, rejected drafts included. Two columns, as-metered and modeled, never blended. |

## Measured gates

`make gates` regenerates this table. Source: [reports/self_evaluation.json](reports/self_evaluation.json).
G4, G5 and G7 also need the arm ledgers that `scripts/run_eval.py --ledger` writes; this table
was built with `--cognyx-ledger reports/arm_cascade_t2048.sqlite --baseline-ledger
reports/arm_strong_t2048.sqlite` and the matching `--labels-*` files. The ledgers are
git-ignored; `run_eval.py --limit 40 --thinking-allowance 2048 --ledger ...` rebuilds them.

| Gate | Measured | Denominator | Mode | Target | Verdict |
|---|---|---|---|---|---|
| G1 contract | 52/52 tests | tests | replay | all contract fixtures pass | **PASS** |
| G2 isolation | 40/40 tests | tests | replay | 0 cross-tenant hits | **PASS** |
| G3 cache safety | 0 false hits; recall 0.61 | 244 negatives; 92 paraphrases | replay | 0 false hits, recall ≥ 70% | **FAIL** |
| G4 quality | retention 1.021; loss -1.87 pp | 40 paired requests | live | ≥ 98%, loss ≤ 2 pp | **PASS** |
| G5 cost | modeled 11.2% [4.9%, 20.9%] | 40 identical requests | live | ≥ 60% reduction | **FAIL** |
| G6 router latency | p95 46.49 ms | 6000 predictions | replay | p95 ≤ 15 ms | **FAIL** |
| G7 structured | 10/10 compliant | 10 structured tasks | live | 100% compliant | **PASS** |
| G8 reliability | 0 errors, 0 isolation leaks, faults 28/28 | 1600 requests | replay | clean at 1/10/25/50 | **PASS** |
| G9 P1 | NO DATA | - | - | judge, drift, Pareto, ONNX | **NO DATA** |

G4, G5 and G7 are the chat mix, live, with a 2048-token thinking allowance on every output cap
(next section). G9 is P1 and out of scope for this build. NO DATA is reported as NO DATA, never
as a pass.

### Two conditions: caps binding, and a thinking allowance

The Claude CLI cannot be told not to think. `MAX_THINKING_TOKENS=0`, `--effort low`,
`--setting-sources project` and `alwaysThinkingEnabled: false` were each tried and each ignored,
and thinking counts against the item's output cap. At the eval items' own caps (64 to 256
tokens) the cap binds on a model's thinking, not its answer. So every workload was measured
twice, same items and arms: at the items' own caps, and with `--thinking-allowance 2048` added
to every cap of every item in every arm. Each report records its `thinking_allowance_tokens`.

| Workload, 40 items | Condition | small-only | strong-only | cascade | accepted / escalated / direct | G4 retention | G5 modeled [95% CI] |
|---|---|---|---|---|---|---|---|
| Chat mix | caps binding | 0.723 | 0.750 | 0.748 | 10 / 0 / 24, 6 typed errors | 0.997 | 16.4% [7.0, 30.3], n=34, **FAIL** |
| Chat mix | +2048 | 0.912 | 0.894 | 0.912 | 10 / 0 / 30 | 1.021 | 11.2% [4.9, 20.9], **FAIL** |
| Tool calls | caps binding | 1.000 | 1.000 | 1.000 | 40 / 0 / 0 | 1.000 | 84.4% [80.1, 88.1], **PASS** |
| Tool calls | +2048 | 0.992 | 1.000 | 0.992 | 40 / 0 / 0 | 0.992 | 82.1% [77.2, 86.2], **PASS** |
| Adversarial tool calls | caps binding | 0.950 | 0.994 | 1.000 | 38 / 2 / 0 | 1.006 | 73.7% [60.5, 82.9], **PASS** |
| Adversarial tool calls | +2048 | 0.994 | 0.985 | 0.994 | 40 / 0 / 0 | 1.008 | 74.3% [70.7, 78.2], **PASS** |
| Arithmetic tool calls | caps binding | 0.592 | 0.908 | 0.950 | 24 / 16 / 0, 1 typed error | 1.046 | 38.2% [19.2, 57.4], **FAIL** |
| Arithmetic tool calls | +2048 | 0.983 | 0.908 | 0.983 | 40 / 0 / 0 | 1.083 | 88.5% [86.8, 90.0], **PASS** |

small-only is claude-haiku-5-5, strong-only claude-sonnet-5-5. G7 passed in every row. The
allowance run cost $16.16 as metered by the CLI (list price, harness preamble included).

What the table says:

- **Every escalation in every run was a truncation.** All 18 drafts the validators rejected had
  hit their output cap (`finish_reason=length`). None was rejected for a wrong value. Once the
  caps stop binding, the cascade accepted all 130 drafts it made and escalated none.
- **A schema-valid wrong value is served.** With the allowance the cascade served two wrong
  arithmetic results (`arith-run-command-05`, `arith-scale-service-01`) and one wrong field on
  each of the plain and adversarial sets. The validators check shape, not truth. G4 counts
  these losses.
- **Retention above 1 is the small model being better here, not verification adding quality.**
  With the allowance, haiku beat sonnet on three of four sets. On arithmetic sonnet returned
  five wrong values (242 for a stock count of 338) and wrapped two correct answers in prose;
  the cascade never asked it.
- **The allowance turned arithmetic G5 from 38% to 89%** because nothing was escalated. It does
  not help the chat mix, where 30 of 40 items are never drafted (below).
- Both chat-mix arms lose the same points to two item defects, not to the models: the JSON
  items hide their schema, so `"extension": "412"` against an integer field is a type the prompt
  never states, and `Newton (N)` fails an exact match. They stay, so the set's hash stays
  comparable across runs, and they cost every arm equally.

### Why G5 fails, and why that is a finding rather than a bug

The router refuses to draft a task no validator can check, so 30 of the 40 evaluated items went
straight to the strong model and spent **no draft tokens at all**. The 10 it did draft are the
JSON items, which are also the shortest. The achievable saving is therefore bounded by how much
of a workload is machine-checkable *and* expensive, and on this task mix it is neither. Accepting
unverifiable drafts would raise the number and break the project's first rule.

### The chat mix by task

40 items, live, identical across arms, 2048-token allowance:

| Arm | micro | code | json | math | qa |
|---|---|---|---|---|---|
| strong-only (baseline) | 0.894 | 1.000 | 0.675 | 1.000 | 0.900 |
| CogNyx cascade | 0.912 | 1.000 | 0.750 | 1.000 | 0.900 |
| small-only | 0.912 | 1.000 | 0.750 | 1.000 | 0.900 |

The cascade served haiku's 10 JSON drafts and sonnet's answers to the other 30. Its whole lead
over the baseline is the JSON column.

## What these numbers are not

- The eval set is **authored in this repository**, 120 items in 24 groups, CC0. It is not a
  sample of any production workload. See [docs/DATA_NOTES.md](docs/DATA_NOTES.md).
- Zero observed false hits is **not proof of zero risk**: it is a count over a finite,
  template-generated set, reported with its denominator.
- Track A disclosed that its word-order guard was designed after seeing held-out failures, so
  that split is no longer blind and the 0/244 needs a fresh confirmation set to stand.
- G6's production-sized benchmark uses **synthetic weights**: it measures the latency of a model
  of that shape, not of a trained router. Three runs on this machine gave 124.4, 61.9 and 46.5 ms.
- Replay load measures **gateway overhead only**. Live latency is dominated by roughly 21 s of
  Claude CLI process start per call and is never published as gateway latency
  ([docs/adr/0001](docs/adr/0001-claude-cli-as-provider.md)).
- The as-metered cost column reads n/a for the comparison because replayed calls were already
  paid for once; billing them again would double count. The modeled column is the comparison.
- The CLI subprocess inherits the user-level Claude settings of the machine that runs it (here
  `effortLevel: xhigh`). How much either model thinks may depend on that, so a run on another
  machine is comparable only with its settings recorded.

## Six defects the evaluation found in itself

Each was found by running the harness, and each was fixed with a test that failed first. The
first four were worth 0.20 of apparent model quality: haiku scored 0.648, then 0.773, then 0.848
on the same answers. The fifth ran the other way and inflated scores. The sixth cost one arm
0.25.

1. JSON fixtures cannot express an int dict key, so a correct `invert_dict` was marked wrong.
2. `exact_match` had no accent folding, so a correctly accented answer scored 0.
3. The Claude CLI exits 1 when a plugin hook fails *after* the model answers; the adapter
   discarded answers already paid for and scored them as model failures.
4. The evidence ledgers are append-only, so re-exporting an arm doubled its rows and inverted G5
   into a 37% cost *increase*.
5. The CLI does not honor `MAX_THINKING_TOKENS=0`: both models think, and thinking counts
   against the item's output cap. When the cap hit mid-answer, the CLI injected a "resume" turn
   and kept only that last turn, which the adapter returned as a complete answer (`315}` for an
   invoice). A continuation that happened to start at the JSON scored as a clean pass, so on the
   arithmetic tool-call set haiku read 0.858 instead of 0.592. An answer that spends more than
   its cap is now `finish_reason=length` with no text, which the cascade already rejects.
   Re-scored, it also hit the chat mix (6 of 40 rows per arm) and the adversarial set (2 of
   40), and not the plain tool-call set (0 of 40, not the 4 the commit that fixed it claimed).
6. The code checker's 10 s sandbox timeout fired on ten correct answers while four CLI
   processes were running, and scored them as code that hangs: sonnet's chat-mix arm read 0.644
   instead of 0.894. Re-scored from the cached answers, each passed in 0.1 s. A timeout now
   gets one retry; code that really hangs hangs twice and still scores 0.

## Run it

```bash
uv sync --extra dev --extra cache     # from backend/
make test                             # 794 passed, 1 skipped (an opt-in live call)
make gates                            # regenerates the table above
python -m app.cache.models            # fetch and verify the pinned ONNX weights
```

Replay mode is the default, so a fresh clone and the test suite never call a paid provider.

```bash
COGNYX_API_KEYS=... COGNYX_ADMIN_API_KEYS=... COGNYX_CACHE=exact \
  uv run uvicorn app.main:app --port 8099
```

The dashboard is a React + Vite app in `frontend/`. Build it once and the gateway serves it at
`/dashboard`:

```bash
cd frontend && npm ci && npm test && npm run build    # unit tests, then frontend/dist
npm run e2e                                            # Playwright in the installed Chrome
npm run dev                                            # hot reload, API proxied to :8099
```

It renders an explicit empty state rather than a zero when a sample set is empty, and stamps
the execution mode (`LIVE` or `REPLAY`) on every panel. The Results view is bundled from
`reports/showcase.json`, which `scripts/build_showcase.py` derives from the run ledgers.

## Read next

- [docs/PRD.md](docs/PRD.md): the specification, and the source of truth.
- [CLAUDE.md](CLAUDE.md): prime directives, the umbrella build plan, stack and conventions.
- [docs/DATA_NOTES.md](docs/DATA_NOTES.md): what the eval set is and is not.
- [docs/adr/0001-claude-cli-as-provider.md](docs/adr/0001-claude-cli-as-provider.md): why the
  provider is the Claude CLI, and what its harness preamble costs.
